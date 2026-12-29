# Changelog fragments

Each change describes itself in a file of its own here instead of editing `CHANGELOG.md`, so that no two pull requests change the same lines and conflict there.

Name the file `<topic>.<section>.md`: the topic is the branch or issue it belongs to (`g349-environment`, `fix-delay-sources`), and the section is one of `added`, `changed`, `deprecated`, `removed`, `fixed` or `security`. A release with much to read also has `highlights`, printed first: the few changes every user should know, each of which has its entry in another section too. A change with entries in two sections writes two files. Each entry is one line starting `- `, written as `CHANGELOG.md` writes its entries, one paragraph per line and never wrapped:

```markdown
- **A network's delays come from one source on every backend.** `Network.delay_source()` decides it ...
```

`python scripts/changelog.py preview` prints the next release's section as it will read, and `python scripts/changelog.py check` refuses a fragment of another name or form; the test suite runs the check. `make release` writes the section into `CHANGELOG.md` under the new version and removes the fragments, in the release commit.
