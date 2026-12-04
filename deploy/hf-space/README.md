---
title: Memory Assistant
emoji: 🧠
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Per-user long-term memory for AI assistants (public demo)
---

# Memory Assistant: public demo

A public demo of [Memory Assistant](https://github.com/munendra07-tech/memory-assistant). It stores short facts
about each visitor, finds them again with hybrid search (embedding + BM25 keywords), and replaces a fact when it
changes.

- **Do not enter personal information.** Memories are deleted after 24 hours and whenever the Space restarts.
- Replies come from an offline echo, not a language model, so the demo costs nothing to run. The memory layer is
  the real one, with the `bge-small-en-v1.5` embedding model.
- Each browser gets its own random user id, and visitors never see each other's memories.
- Measurements, design notes and limits are in the GitHub repository.
