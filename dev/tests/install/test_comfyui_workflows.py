"""The workflows that the plugin ships, as dev/tools/comfyui_workflows.py writes them."""

import json
import re
import unittest
from collections import Counter

from dev.tools import comfyui_workflows as workflows
from install import generation_models

FILES = {
    file
    for model in generation_models.MODELS
    for file in model.with_steps(*model.steps).files.values()
}


def speeds():
    """Of what the files are written from; not MiniMax-H3-Image where its file is not here, which
    states its noise levels."""
    return workflows._speeds(lambda _: None)


class WorkflowTests(unittest.TestCase):
    def test_each_opens_as_one_block_with_the_prompt_and_the_seed(self):
        for workflow in workflows.FOLDER.glob("*.json"):
            with self.subTest(workflow=workflow.name):
                page = json.loads(workflow.read_text())
                kinds = {each["type"] for each in page["nodes"]}
                [block] = page["definitions"]["subgraphs"]
                self.assertLessEqual(
                    kinds,
                    {
                        block["id"],
                        "MarkdownNote",
                        "LoadImage",
                        "SaveImage",
                        "SaveVideo",
                    },
                )
                [shown] = (n for n in page["nodes"] if n["type"] == block["id"])
                names = {name for _, name in shown["properties"]["proxyWidgets"]}
                self.assertIn("noise_seed", names)
                self.assertTrue(names & {"text", "prompt"})
                self.assertEqual("sparse_attention" in names, "Video" in workflow.name)

    def test_they_link_to_the_files_that_the_installer_knows(self):
        known = {(source.repo, source.revision, name) for source, name in FILES}
        link = re.compile(
            r"https://huggingface\.co/([^/\s]+/[^/\s]+)/resolve/([^/\s]+)/([^\s\")\\]+)"
        )
        for workflow in workflows.FOLDER.glob("*.json"):
            with self.subTest(workflow=workflow.name):
                links = set(link.findall(workflow.read_text()))
                self.assertTrue(links)
                self.assertLessEqual(links, known)

    def test_no_value_and_no_link_is_lost_on_the_way_to_the_file(self):
        """dev/tests/comfyui/workflows.py runs what the files are written from, where ComfyUI
        refuses a node that lacks an input, and ComfyUI's page opens the files."""
        for speed in speeds():
            page = json.loads((workflows.FOLDER / f"{speed.title}.json").read_text())
            [block] = page["definitions"]["subgraphs"]
            nodes = {each["id"]: each for each in page["nodes"] + block["nodes"]}
            [shown] = (each for each in page["nodes"] if each["type"] == block["id"])
            # What the block is given and what it makes, by what is linked to it from outside.
            given, made = {}, {}
            for _, start, slot, end, to, _ in page["links"]:
                if end == shown["id"]:
                    given[to] = start, slot
                else:
                    made.setdefault(slot, []).append((end, to))
            linked = set()
            for link in block["links"]:
                start = link["origin_id"], link["origin_slot"]
                if link["origin_id"] == workflows.GIVEN:
                    start = given[link["origin_slot"]]
                ends = [(link["target_id"], link["target_slot"])]
                if link["target_id"] == workflows.MADE:
                    ends = made[link["target_slot"]]
                linked |= {
                    (*start, end, nodes[end]["inputs"][to]["name"]) for end, to in ends
                }
            # What it shows is there to be shown.
            for number, widget in shown["properties"]["proxyWidgets"]:
                with self.subTest(workflow=speed.title, widget=widget):
                    self.assertIn(int(number), {each["id"] for each in block["nodes"]})
            wanted = set()
            for name, each in workflows.graph(speed).items():
                number, values = workflows.NUMBERS[name], Counter()
                for given, value in each["inputs"].items():
                    if isinstance(value, list):
                        start, slot = value
                        wanted.add((workflows.NUMBERS[start], slot, number, given))
                    else:
                        values[repr(value)] += 1
                has = Counter(map(repr, nodes[number]["widgets_values"]))
                with self.subTest(workflow=speed.title, node=name):
                    self.assertFalse(values - has)
            with self.subTest(workflow=speed.title):
                self.assertEqual(linked, wanted)


if __name__ == "__main__":
    unittest.main()
