# Codex — Post-Prompt Verification & Safe Git Push

Run this checklist **after completing each implementation prompt** in this repository. Treat the current prompt as one isolated change set. Do not start the next prompt until this process is complete.

## 1. Protect the repository first
- Confirm the repository root, current branch, `git status`, `git diff`, and latest commit (`git log -1`).
- Identify which changes belong to the prompt just completed. Preserve all pre-existing user changes; never overwrite, reset, stash, or discard them.
- Inspect the actual code and project scripts before choosing commands. Do not assume files, scripts, or behavior exist.
- If the working tree contains unrelated/pre-existing changes and you cannot safely separate them, **stop before staging or committing** and report the exact files.

## 2. Verify the implementation
- Review the complete diff for correctness, scope, accidental edits, debug code, TODO placeholders, generated files, and unrelated formatting churn.
- Check that the implementation satisfies the prompt end-to-end (UI, API, backend/data flow, persistence, errors/loading states, and backward compatibility where applicable). A UI-only implementation is not complete when backend behavior is required.
- Add or update focused tests for new behavior and important edge cases. Do not weaken, delete, skip, or rewrite existing tests merely to obtain a pass.
- Run focused tests first, then the relevant existing regression suites and production builds. For the currently documented Aether setup, use the available local environment:
  ```bash
  cd backend
  .venv/bin/python -m pytest tests -q
  .venv/bin/python -m pytest ../evaluation/tests -q -m "not slow"
  cd ../frontend
  ./node_modules/.bin/tsc -b
  npm run build
  ```
  Run these from the repository root by applying the correct directory changes. If a command/environment is unavailable, inspect the project configuration and use its documented equivalent; do not install or upgrade dependencies without need or permission.
- Do not require live Gemini/Groq calls or spend API quota for routine verification. Use deterministic/offline tests where supported. Never report an unrun test as passed.
- If any relevant test, type-check, or build fails, investigate and fix issues introduced by this prompt, then rerun the affected checks. If a failure is unrelated, pre-existing, requires credentials, or cannot be resolved safely, **do not commit or push**; report it clearly.

## 3. Security and change review
- Inspect staged and unstaged diffs. Stage **only** files belonging to this prompt; never use `git add .` or `git add -A`.
- Do not commit `.env` files, API keys, credentials, tokens, local databases, caches, virtual environments, build output, private data, or other generated artifacts. Check the diff for secrets before committing.
- Do not make unrelated refactors, alter project behavior outside the prompt, change dependency versions unnecessarily, or modify Git history.
- If the change alters documented behavior or setup, update the relevant documentation.

## 4. Commit identity — use my GitHub account
Set repository-local identity (do not change global Git settings):
```bash
git config --local user.name "shresthgoel77-png"
git config --local user.email "shresthgoel77@gmail.com"
```
Before committing, verify:
```bash
git config --local user.name
git config --local user.email
git var GIT_AUTHOR_IDENT
git var GIT_COMMITTER_IDENT
```
Both author and committer must use the identity above. Do not use Codex, ChatGPT, OpenAI, or an agent identity. GitHub associates commits with the account when this email is verified/added to that GitHub account; the username itself is not an email address.

## 5. Commit and push safely
Only after all applicable checks pass:
1. Re-check `git status`, the exact staged diff (`git diff --cached`), and the identity.
2. Create one clear, prompt-scoped commit, e.g. `feat: add source-scoped retrieval`.
3. Confirm the commit author and changed files with `git show --no-patch --format=fuller HEAD` and `git show --stat --oneline HEAD`.
4. Fetch/check the remote and upstream status. Confirm `origin` points to `https://github.com/shresthgoel77-png/Aether` (or the equivalent authenticated SSH URL), and ensure the current branch has no unexpected divergence.
5. Push **only the current branch** to its configured upstream (or set upstream to the matching `origin/<current-branch>` when clearly safe). Never force-push, rewrite history, push tags, or push to a different repository/branch.
6. Verify the push succeeded and report the branch, commit SHA, author, checks run, and push result.

If authentication fails, the remote is unexpected, the branch is protected, upstream/divergence is unclear, or any safety check is uncertain, stop and explain the exact blocker. Do not bypass protections or attempt destructive workarounds.

## 6. Final report after every prompt
Give a concise report containing:
- What was implemented and the files changed.
- Tests, type-checks, and builds actually run, with pass/fail/blocked status.
- Any remaining limitations or checks not run (and why).
- Commit SHA and verified author identity.
- Branch and whether the push was confirmed.

**Completion rule:** A prompt is complete only when its implementation is verified and its scoped commit is safely pushed, or when a clear blocker is reported. Never claim success without evidence.
