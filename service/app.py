from flask import Flask
from .routes import bp
from config.logging_config import setup_logging
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

def create_app():
    setup_logging()

    # Project root = two levels up from this file
    BASE_DIR = Path(__file__).resolve().parent.parent

    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static"),
    )

    app.register_blueprint(bp)
    return app

app = create_app()