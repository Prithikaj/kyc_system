"""
Flask application factory.
"""

from flask import Flask
from flask_cors import CORS


def create_app():
    app = Flask(
        __name__,
        template_folder="../templates",
        static_folder="../static",
    )
    CORS(app)

    from app.routes import bp
    app.register_blueprint(bp)

    return app
