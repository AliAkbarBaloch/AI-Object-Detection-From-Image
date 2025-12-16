from flask import Flask
from flask_restx import Api
from werkzeug.exceptions import BadRequest
from flask import jsonify
from flask_cors import CORS

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32 MB max upload size
CORS(app, resources={r"/*": {"origins": "*"}})
#api = Api(app, title='Object Counter API', description='API for counting objects in images and correcting results',doc="/docs")
api = Api(
    app, 
    version="1.0",
    title="Object Counter API",
    description="Upload an image to count objects and correct results",
    doc="/docs"
    )
app.api = api 

# from app import routes
from . import routes  # This must be after api is created!

@app.errorhandler(BadRequest)
def handle_bad_request(e):
    return jsonify({'error': 'Bad request', 'message': str(e)}), 400



if __name__ == '__main__':
    app.run(debug=True)
