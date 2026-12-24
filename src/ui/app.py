"""Streamlit entry point for the waste classification application.

TODO: Add upload handling, approach selection, pipeline orchestration, and result views.
"""

from __future__ import annotations


def main() -> None:
    """Start the Streamlit interface once its application flow is implemented."""
    try:
        import streamlit as st
    except ImportError as exc:  # pragma: no cover - depends on optional runtime setup
        raise RuntimeError("Install the project dependencies to launch the UI.") from exc

    st.set_page_config(page_title="Waste Classification", layout="wide")
    st.title("Waste Classification and Sorting")
    st.info("Application scaffold: classification pipelines are not implemented yet.")


if __name__ == "__main__":
    main()
