import sqlite3
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, MessagesState, StateGraph

from backend import api


class SessionDeletionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        root = Path(self.temporary_directory.name)
        self.store = api.SessionStore(root / "sessions.sqlite3")
        self.connection = sqlite3.connect(root / "checkpoints.db", check_same_thread=False)
        self.addCleanup(self.connection.close)
        self.checkpointer = SqliteSaver(self.connection)

        builder = StateGraph(MessagesState)
        builder.add_node("keep_state", lambda state: {})
        builder.set_entry_point("keep_state")
        builder.add_edge("keep_state", END)
        self.graph = builder.compile(checkpointer=self.checkpointer)

        self.vector_namespaces = {}
        self.fail_after_namespace_delete = False
        vector_store = ModuleType("backend.vector_store")
        vector_store.snapshot_namespace = self._snapshot_namespace
        vector_store.delete_namespace = self._delete_namespace
        vector_store.restore_namespace = self._restore_namespace
        vector_store.list_papers = lambda session_id: [
            vector["metadata"]["title"]
            for vector in self.vector_namespaces.get(session_id, [])
        ]
        self.vector_store_patch = patch.dict(
            sys.modules, {"backend.vector_store": vector_store}
        )
        self.vector_store_patch.start()
        self.addCleanup(self.vector_store_patch.stop)

        self.session_store_patch = patch.object(api, "session_store", self.store)
        self.session_store_patch.start()
        self.addCleanup(self.session_store_patch.stop)
        self.graph_patch = patch.object(api, "get_graph", return_value=self.graph)
        self.graph_patch.start()
        self.addCleanup(self.graph_patch.stop)
        self.client = TestClient(api.app)

    def _snapshot_namespace(self, session_id: str) -> list[dict]:
        return deepcopy(self.vector_namespaces.get(session_id, []))

    def _delete_namespace(self, session_id: str) -> None:
        self.vector_namespaces.pop(session_id, None)
        if self.fail_after_namespace_delete:
            raise RuntimeError("simulated Pinecone timeout after deletion")

    def _restore_namespace(self, session_id: str, vectors: list[dict]) -> None:
        self.vector_namespaces[session_id] = deepcopy(vectors)

    def _create_session_with_data(self, title: str) -> str:
        session = self.store.create()
        session_id = session["id"]
        self.graph.invoke(
            {"messages": [HumanMessage(content=f"history for {title}")]},
            {"configurable": {"thread_id": session_id}},
        )
        self.vector_namespaces[session_id] = [
            {
                "id": f"vector-{title}",
                "values": [0.1, 0.2],
                "metadata": {"title": title, "text": f"document for {title}"},
            }
        ]
        return session_id

    def test_deleting_one_session_preserves_other_sessions_data(self) -> None:
        deleted_id = self._create_session_with_data("delete-me")
        kept_id = self._create_session_with_data("keep-me")

        response = self.client.delete(f"/api/sessions/{deleted_id}")

        self.assertEqual(response.status_code, 204)
        self.assertIsNone(self.store.get(deleted_id))
        self.assertIsNotNone(self.store.get(kept_id))
        self.assertEqual(
            self.client.get(f"/api/sessions/{kept_id}/history").json()["messages"][0]["content"],
            "history for keep-me",
        )
        self.assertEqual(
            self.client.get(f"/api/sessions/{kept_id}/documents").json()["documents"],
            ["keep-me"],
        )
        self.assertNotIn(deleted_id, self.vector_namespaces)
        self.assertIn(kept_id, self.vector_namespaces)
        self.assertEqual(
            len(list(self.checkpointer.list({"configurable": {"thread_id": deleted_id}}))),
            0,
        )

    def test_failed_namespace_delete_restores_session_history_and_vectors(self) -> None:
        session_id = self._create_session_with_data("rollback-me")
        self.fail_after_namespace_delete = True

        response = self.client.delete(f"/api/sessions/{session_id}")

        self.assertEqual(response.status_code, 503)
        self.assertIn("all changes were rolled back", response.json()["detail"])
        self.assertIsNotNone(self.store.get(session_id))
        self.assertEqual(
            self.client.get(f"/api/sessions/{session_id}/history").json()["messages"][0]["content"],
            "history for rollback-me",
        )
        self.assertEqual(
            self.client.get(f"/api/sessions/{session_id}/documents").json()["documents"],
            ["rollback-me"],
        )


if __name__ == "__main__":
    unittest.main()
