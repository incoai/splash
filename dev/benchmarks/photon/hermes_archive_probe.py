"""Inject a pinned repository archive for the full vs selected evidence pilot."""

import json

from hermes_evidence import source_spans


class Replay:
    def __init__(
        self,
        archive,
        budget,
        endpoint,
        key,
        complete,
        reliable=False,
        scoped=False,
        adaptive=False,
    ):
        self.adaptive = adaptive
        self.scoped = scoped
        self.reliable = reliable
        self.files = json.loads(archive.read_text())
        self.spans = source_spans(self.files) if budget else []
        self.budget = budget
        self.endpoint = endpoint
        self.key = key
        self.send = complete
        self.rendered = {}
        self.measurements = []

    def count(self, text):
        raise NotImplementedError(
            "Bind replay.count to the target tokenizer before use"
        )
