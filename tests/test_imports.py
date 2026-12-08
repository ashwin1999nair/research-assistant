from fastapi import FastAPI

def test_main_imports_and_app_exists():
    # Importing main loads the embedding model (vectorstore, pulled in via
    # cache and synthesis_agent), so this test is slower than the rest.
    import main
    assert isinstance(main.app, FastAPI)
