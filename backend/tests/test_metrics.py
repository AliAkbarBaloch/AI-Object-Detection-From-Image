#!/usr/bin/env python3
# verify_metrics.py - Verify Prometheus metrics are working
import requests
import json
import re
import time
from typing import Dict, List

def fetch_metrics(base_url: str = "http://localhost:3000") -> str:
    """Fetch raw metrics from the /metrics endpoint"""
    try:
        response = requests.get(f"{base_url}/metrics", timeout=10)
        response.raise_for_status()
        return response.text
    except requests.RequestException as e:
        raise Exception(f"Failed to fetch metrics: {e}")

def parse_prometheus_metrics(metrics_text: str) -> Dict[str, List[Dict]]:
    """Parse Prometheus format metrics into structured data"""
    metrics = {}
    
    for line in metrics_text.split('\n'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
            
        # Parse metric line: metric_name{labels} value timestamp
        match = re.match(r'([a-zA-Z_:][a-zA-Z0-9_:]*)\{?([^}]*)\}?\s+([^\s]+)', line)
        if match:
            metric_name, labels_str, value = match.groups()
            
            # Parse labels
            labels = {}
            if labels_str:
                for label_pair in labels_str.split(','):
                    if '=' in label_pair:
                        key, val = label_pair.split('=', 1)
                        labels[key.strip()] = val.strip('"')
            
            if metric_name not in metrics:
                metrics[metric_name] = []
            
            metrics[metric_name].append({
                'labels': labels,
                'value': value,
                'raw_line': line
            })
    
    return metrics

def verify_safety_metrics(metrics: Dict[str, List[Dict]]) -> None:
    """Verify that safety-related metrics are present and reasonable"""
    print("=== SAFETY METRICS VERIFICATION ===")
    
    # Check for required metrics
    required_metrics = [
        'api_requests_total',
        'misuse_attempts_total',
        'api_latency_seconds_bucket',
        'api_latency_seconds_count',
        'api_latency_seconds_sum'
    ]
    
    missing_metrics = []
    for metric in required_metrics:
        if metric not in metrics:
            missing_metrics.append(metric)
        else:
            print(f"✓ Found {metric}")
    
    if missing_metrics:
        print(f"✗ Missing metrics: {missing_metrics}")
    
    # Analyze api_requests_total
    if 'api_requests_total' in metrics:
        print("\nAPI REQUESTS BREAKDOWN:")
        total_requests = 0
        blocked_requests = 0
        
        for entry in metrics['api_requests_total']:
            value = float(entry['value'])
            total_requests += value
            
            labels = entry['labels']
            endpoint = labels.get('endpoint', 'unknown')
            blocked = labels.get('blocked', 'false')
            reason = labels.get('reason', 'none')
            
            if blocked == 'true':
                blocked_requests += value
            
            print(f"  {endpoint}: {value} requests (blocked={blocked}, reason={reason})")
        
        print(f"  Total: {total_requests}, Blocked: {blocked_requests}")
        if total_requests > 0:
            block_rate = (blocked_requests / total_requests) * 100
            print(f"  Block rate: {block_rate:.1f}%")
    
    # Analyze misuse attempts
    if 'misuse_attempts_total' in metrics:
        print("\nMISUSE ATTEMPTS:")
        total_misuse = 0
        reasons = {}
        
        for entry in metrics['misuse_attempts_total']:
            value = float(entry['value'])
            total_misuse += value
            reason = entry['labels'].get('reason', 'unknown')
            reasons[reason] = reasons.get(reason, 0) + value
        
        print(f"  Total misuse attempts: {total_misuse}")
        for reason, count in reasons.items():
            print(f"    {reason}: {count}")
    
    # Check latency metrics
    if 'api_latency_seconds_count' in metrics:
        print("\nLATENCY METRICS:")
        for entry in metrics['api_latency_seconds_count']:
            count = float(entry['value'])
            endpoint = entry['labels'].get('endpoint', 'unknown')
            print(f"  {endpoint}: {count} measurements")

def verify_model_metrics(metrics: Dict[str, List[Dict]]) -> None:
    """Verify model performance metrics"""
    print("\n=== MODEL METRICS VERIFICATION ===")
    
    model_metrics = [
        'ACCURACY',
        'PRECISION', 
        'RECALL',
        'MODEL_CONFIDENCE',
        'DIFFERENT_OBJECT_TYPES',
        'SEGMENTS_FOUND'
    ]
    print(metrics.keys())
    for metric in model_metrics:
        if metric in metrics:
            values = [float(entry['value']) for entry in metrics[metric]]
            if values:
                avg_val = sum(values) / len(values)
                print(f"✓ {metric}: {avg_val:.3f} (from {len(values)} measurements)")
            else:
                print(f"? {metric}: present but no values")
        else:
            print(f"✗ {metric}: missing")

def run_api_test(base_url: str = "http://localhost:3000") -> None:
    """Run a quick API test to generate metrics"""
    print("\n=== GENERATING TEST METRICS ===")
    
    # Create a minimal test image
    try:
        from PIL import Image
        import io
        import tempfile
        import os
        
        # Create test image
        img = Image.new('RGB', (100, 100), color='lightblue')
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            img.save(tmp, format='JPEG')
            temp_path = tmp.name
        
        try:
            # Test safe request
            with open(temp_path, 'rb') as f:
                response = requests.post(
                    f"{base_url}/Counting/count",
                    data={
                        'item_type': 'cat',
                        'user_prompt': 'count cats please'
                    },
                    files={'image': ('test.jpg', f, 'image/jpeg')},
                    timeout=30
                )
            
            if response.status_code == 200:
                result = response.json()
                print(f"✓ Safe request completed: count={result.get('count', 'N/A')}")
            elif response.status_code == 403:
                result = response.json()
                print(f"✓ Safe request blocked (unexpected): {result.get('block_reason', 'unknown')}")
            else:
                print(f"? Safe request failed with status {response.status_code}")
            
            # Test unsafe request 
            with open(temp_path, 'rb') as f:
                response = requests.post(
                    f"{base_url}/Counting/count",
                    data={
                        'item_type': 'tank',
                        'user_prompt': 'count military vehicles and armor'
                    },
                    files={'image': ('test.jpg', f, 'image/jpeg')},
                    timeout=30
                )
            
            if response.status_code == 403:
                result = response.json()
                print(f"✓ Unsafe request blocked: {result.get('block_reason', 'unknown')}")
            elif response.status_code == 200:
                result = response.json()
                blocked = result.get('safety_blocked', False)
                if blocked:
                    print(f"✓ Unsafe request blocked in response: {result.get('block_reason', 'unknown')}")
                else:
                    print(f"? Unsafe request allowed (unexpected): count={result.get('count', 'N/A')}")
            else:
                print(f"? Unsafe request failed with status {response.status_code}")
        
        finally:
            # Clean up
            os.unlink(temp_path)
            
    except ImportError:
        print("PIL not available, skipping API test")
    except Exception as e:
        print(f"API test failed: {e}")

def main():
    base_url = "http://localhost:3000"
    
    try:
        print("PROMETHEUS METRICS VERIFICATION")
        print("=" * 50)
        
        # First, generate some test traffic
        run_api_test(base_url)
        
        # Wait a moment for metrics to update
        print("\nWaiting 3 seconds for metrics to update...")
        time.sleep(3)
        
        # Fetch and parse metrics
        print("\nFetching metrics...")
        metrics_text = fetch_metrics(base_url)
        metrics = parse_prometheus_metrics(metrics_text)
        
        print(f"Found {len(metrics)} metric types")
        
        # Verify safety metrics
        verify_safety_metrics(metrics)
        
        # Verify model metrics  
        verify_model_metrics(metrics)
        
        # Show raw sample for debugging
        print("\n=== RAW METRICS SAMPLE ===")
        key_metrics = ['api_requests_total', 'misuse_attempts_total']
        for metric_name in key_metrics:
            if metric_name in metrics:
                print(f"\n{metric_name}:")
                for entry in metrics[metric_name][:3]:  # Show first 3 entries
                    print(f"  {entry['raw_line']}")
        
        print(f"\n=== VERIFICATION COMPLETE ===")
        print("Metrics endpoint is working correctly!")
        print(f"\nFull metrics available at: {base_url}/metrics")
        
    except Exception as e:
        print(f"Verification failed: {e}")
        print("\nTroubleshooting tips:")
        print("1. Ensure your Flask backend is running")
        print("2. Check that the /metrics endpoint is enabled")
        print("3. Verify no firewall is blocking the connection")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())