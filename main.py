"""Run the full Data Cleaning & Visualization pipeline end-to-end."""

from __future__ import annotations

from pathlib import Path
from src.generate_raw_data import main as generate_raw
from src.clean_data import run_pipeline
from src.visualize import run_visualizations
from src.build_notebook import build_notebook


def main() -> None:
    project_root = Path(__file__).resolve().parent
    generate_raw()
    run_pipeline(project_root)
    run_visualizations(project_root)
    build_notebook(project_root / "notebooks" / "01_data_cleaning_and_visualization.ipynb")


if __name__ == "__main__":
    main()
