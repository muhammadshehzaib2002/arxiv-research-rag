import asyncio
import json
import unittest
from types import SimpleNamespace
from threading import Event
from unittest.mock import patch

from rag_system import app


class QueryProgressTests(unittest.TestCase):
    def test_closing_client_stream_stops_worker_at_its_next_update(self):
        resume, ended = Event(), Event()
        def fake_query(*args, on_token, **kwargs):
            on_token("First chunk")
            try:
                if not resume.wait(3):
                    raise AssertionError("Client did not close the stream")
                on_token("Second chunk")
                raise AssertionError("Disconnected client must stop streaming")
            except app.StreamInterruptedError:
                pass
            finally:
                ended.set()
            return "", []
        async def consume():
            slots = asyncio.Semaphore(1)
            with patch.object(app, "collection", object()), patch.object(app, "query_slots", slots), patch.object(
                app, "query_rag", side_effect=fake_query
            ):
                response = await app.stream_query(app.QueryRequest(query="Explain research"))
                try:
                    async for chunk in response.body_iterator:
                        if json.loads(chunk)["type"] == "delta":
                            break
                    await response.body_iterator.aclose()
                finally:
                    resume.set()
                self.assertTrue(await asyncio.to_thread(ended.wait, 3))
                await asyncio.wait_for(slots.acquire(), 3)
                slots.release()
        asyncio.run(consume())

    def test_answer_deltas_reach_client_before_generation_finishes(self):
        finish = Event()
        def fake_query(*args, on_token, on_sources, **kwargs):
            on_sources([{"index": 1, "title": "Paper"}])
            on_token("First ")
            if not finish.wait(3):
                raise AssertionError("Client did not receive the first answer chunk")
            on_token("answer [Source 1].")
            return "First answer [Source 1].", [{"index": 1, "title": "Paper"}]

        async def consume():
            with patch.object(app, "collection", object()), patch.object(app, "query_rag", side_effect=fake_query):
                response = await app.stream_query(app.QueryRequest(query="Explain research"))
                events = []
                try:
                    async for chunk in response.body_iterator:
                        payload = json.loads(chunk)
                        events.append(payload)
                        if payload["type"] == "delta":
                            self.assertNotIn("result", [item["type"] for item in events])
                            finish.set()
                finally:
                    finish.set()
                return events
        events = asyncio.run(consume())
        self.assertEqual([item["type"] for item in events], ["status", "sources", "delta", "delta", "result"])
        self.assertEqual("".join(item["text"] for item in events if item["type"] == "delta"), events[-1]["answer"])

    def test_partial_generation_failure_ends_with_error_without_success_result(self):
        def fake_query(*args, on_token, **kwargs):
            on_token("Partial answer")
            raise RuntimeError("provider failed")
        async def consume():
            with patch.object(app, "collection", object()), patch.object(app, "query_rag", side_effect=fake_query):
                response = await app.stream_query(app.QueryRequest(query="Explain research"))
                return [json.loads(chunk) async for chunk in response.body_iterator]
        events = asyncio.run(consume())
        self.assertEqual([item["type"] for item in events], ["status", "delta", "error"])

    def test_stream_reports_real_live_search_stage(self):
        def fake_query(*args, progress=None, **kwargs):
            progress("live_search")
            progress("writing_live_answer")
            return "Answer from a live paper", [{"title": "Example"}]

        async def consume():
            with patch.object(app, "collection", object()), patch.object(app, "query_rag", side_effect=fake_query):
                response = await app.stream_query(app.QueryRequest(query="papers about quantum computing"))
                chunks = [chunk async for chunk in response.body_iterator]
                return response, [json.loads(chunk) for chunk in chunks]

        response, events = asyncio.run(consume())
        self.assertEqual(response.headers["x-accel-buffering"], "no")
        self.assertEqual([event.get("stage") for event in events[:-1]], [
            "local_search", "live_search", "writing_live_answer"
        ])
        self.assertEqual(events[-1]["type"], "result")
        self.assertEqual(events[-1]["sources"][0]["title"], "Example")

    def test_greeting_stream_finishes_without_search(self):
        async def consume():
            with patch.object(app, "query_rag", side_effect=AssertionError("search used")):
                response = await app.stream_query(app.QueryRequest(query="hello"))
                return [json.loads(chunk) async for chunk in response.body_iterator]

        events = asyncio.run(consume())
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["type"], "result")

    def test_stream_does_not_publish_results_completed_after_deadline(self):
        clock = [100.0]

        def completed_late(*args, **kwargs):
            clock[0] = 101.0
            return "late answer", []

        async def consume():
            with patch.object(app, "collection", object()), patch.object(app, "QUERY_TIMEOUT_SECONDS", 0.5), patch.object(
                app, "query_rag", side_effect=completed_late
            ), patch.object(app, "time", SimpleNamespace(monotonic=lambda: clock[0])):
                response = await app.stream_query(app.QueryRequest(query="papers about quantum computing"))
                return [json.loads(chunk) async for chunk in response.body_iterator]

        events = asyncio.run(consume())
        self.assertEqual(events[-1]["type"], "error")
        self.assertIn("too long", events[-1]["message"])
        self.assertFalse(any(event["type"] == "result" for event in events))


if __name__ == "__main__":
    unittest.main()
