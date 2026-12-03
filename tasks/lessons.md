# Lessons

- Never edit a shell script while bash is executing it (bash reads scripts by byte offset as it runs). To change `run_all.sh` mid-run: stop it, edit, restart; every stage resumes. (2026-11-19, caught before damage)
- Partial downloads from huggingface_hub 2.x (xet) are written out of order and use a random temp name per run, so they cannot be resumed or reused; use `curl -C -` to a fixed path for multi-GB files. (2026-11-19)
- When a test harness uses multiprocessing with spawn, guard its top level with `if __name__ == '__main__'` and pass overrides through the environment, not by monkeypatching module globals. (2026-11-19)
- Don't run MPS encoding while Ollama generates: they share the GPU and generation slowed about 10x. Use the CPU for side tests. (2026-11-19)
- Validate a parser on the outputs of the model actually used, not only on the reference logs. The sub-question parser matched TeleRAG (GPT-3.5) at 88.5 percent but mangled Llama formats; caught only by reading the first 35 Llama outputs. (2026-11-19)
- An id mapping needs a content check, not only a format check. Stage 5b mapped rows to faiss ids correctly, but faiss ids are 0-based and passage ids 1-based; only re-encoding the retrieved text and comparing its score with the stored score proves the mapping. Also never delete a source file before the checks that use it have passed. (2026-11-19)
- Escape sequences for long dashes (`–`, `—`) written through the Edit or Write tools land in files as the real characters, and a zsh grep can miss them. Scan with Python (`'–' in text`) and make builds fail on any long dash. (2026-12-02, caught twice by subagents before commit)
