# Lessons

- Never edit a shell script while bash is executing it (bash reads scripts by byte offset as it runs). To change `run_all.sh` mid-run: stop it, edit, restart; every stage resumes. (2026-11-19, caught before damage)
- Partial downloads from huggingface_hub 2.x (xet) are written out of order and use a random temp name per run, so they cannot be resumed or reused; use `curl -C -` to a fixed path for multi-GB files. (2026-11-19)
- When a test harness uses multiprocessing with spawn, guard its top level with `if __name__ == '__main__'` and pass overrides through the environment, not by monkeypatching module globals. (2026-11-19)
- Don't run MPS encoding while Ollama generates: they share the GPU and generation slowed about 10x. Use the CPU for side tests. (2026-11-19)
