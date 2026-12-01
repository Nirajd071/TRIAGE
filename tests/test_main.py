import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.main import cmd_prepare

class TestPrepareCommand(unittest.TestCase):
    def test_passes_max_rows_to_vector_store_builder(self):
        graph = SimpleNamespace(graph=SimpleNamespace(number_of_nodes=lambda: 0, number_of_edges=lambda: 0))
        collection = SimpleNamespace(count=lambda: 0)
        build_vector_store = Mock(return_value=collection)
        ingest_clinical_chunks = Mock(return_value=0)
        download_module = types.ModuleType("src.data.download_datasets")
        download_module.download_all = Mock(return_value={"primekg": "/tmp/kg.csv"})
        graph_module = types.ModuleType("src.data.build_knowledge_graph")
        graph_module.load_knowledge_graph = Mock(return_value=graph)
        vector_module = types.ModuleType("src.data.build_vector_store")
        vector_module.build_vector_store = build_vector_store
        vector_module.ingest_clinical_chunks = ingest_clinical_chunks
        linker_module = types.ModuleType("src.core.entity_linker")

        class StubLinker:
            node_names = []

            def build_index(self, _graph):
                pass

        linker_module.SapBERTLinker = StubLinker

        class StubPath:
            def __init__(self, path):
                self.path = path

            def exists(self):
                return False

            def glob(self, _pattern):
                return []

        modules = {
            "src.data.download_datasets": download_module,
            "src.data.build_knowledge_graph": graph_module,
            "src.data.build_vector_store": vector_module,
            "src.core.entity_linker": linker_module,
        }
        with (
            patch.dict(sys.modules, modules),
            patch("src.main.Path", StubPath),
            patch("src.main.print"),
        ):
            cmd_prepare(SimpleNamespace(rebuild=False, max_rows=123))

        build_vector_store.assert_called_once()
        self.assertEqual(build_vector_store.call_args.kwargs["max_rows"], 123)

    def test_prepare_include_textbooks_reuses_existing_chroma_and_ingests(self):
        from pathlib import Path
        import tempfile

        graph = SimpleNamespace(graph=SimpleNamespace(number_of_nodes=lambda: 10, number_of_edges=lambda: 20))
        collection = SimpleNamespace(count=lambda: 500)
        load_vector_store = Mock(return_value=collection)
        build_vector_store = Mock(return_value=collection)
        ingest_clinical_chunks = Mock(return_value=12)

        download_module = types.ModuleType("src.data.download_datasets")
        download_module.download_all = Mock(return_value={"primekg": "/tmp/kg.csv", "textbooks": "/tmp/tb.jsonl"})
        graph_module = types.ModuleType("src.data.build_knowledge_graph")
        graph_module.load_knowledge_graph = Mock(return_value=graph)
        vector_module = types.ModuleType("src.data.build_vector_store")
        vector_module.load_vector_store = load_vector_store
        vector_module.build_vector_store = build_vector_store
        vector_module.ingest_clinical_chunks = ingest_clinical_chunks
        linker_module = types.ModuleType("src.core.entity_linker")

        class StubLinker:
            node_names = []
            def build_index(self, _graph):
                pass
        linker_module.SapBERTLinker = StubLinker

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data" / "vectordb").mkdir(parents=True)
            (root / "data" / "vectordb" / "chroma.sqlite3").write_bytes(b"sqlite")
            (root / "data" / "processed").mkdir(parents=True)
            (root / "data" / "processed" / "chunks.jsonl").write_text("", encoding="utf-8")

            with (
                patch.dict(sys.modules, {
                    "src.data.download_datasets": download_module,
                    "src.data.build_knowledge_graph": graph_module,
                    "src.data.build_vector_store": vector_module,
                    "src.core.entity_linker": linker_module,
                }),
                patch("src.config.PROJECT_ROOT", root),
                patch("src.config.VECTORDB_DIR", root / "data" / "vectordb"),
                patch("src.config.PROCESSED_DATA_DIR", root / "data" / "processed"),
                patch("src.config.BM25_INDEX_PATH", root / "data" / "bm25" / "bm25_index.pkl"),
                patch("src.main.print"),
            ):
                cmd_prepare(SimpleNamespace(rebuild=False, max_rows=None, include_textbooks=True))

        download_module.download_all.assert_called_once_with(include_textbooks=True)
        load_vector_store.assert_called_once()
        build_vector_store.assert_not_called()
        self.assertEqual(ingest_clinical_chunks.call_count, 2)
        self.assertEqual(ingest_clinical_chunks.call_args_list[1].kwargs["source_tag"], "textbooks")

if __name__ == "__main__":
    unittest.main()
