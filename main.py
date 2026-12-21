import sys

from src.config import DB_PATH
from src.data_loader import generate
from src.evaluate import evaluate
from src.rules import save
from src.train import train

if __name__ == "__main__":
    if "--reset" in sys.argv or not DB_PATH.exists():
        print("Generating sample data")
        generate()
    save()
    print("Training")
    train()
    print("Evaluating")
    evaluate()
    print("Done. Start the dashboard with: streamlit run app.py")
