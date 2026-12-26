"""Run a `SimulationStudy` end to end: its experiments, its analyses, its figures, and the provenance of every container it writes.

`tvbo run` and [`SimulationStudy.run()`](/api/classes/study.qmd#tvbo.specify.datamodel.SimulationStudy.run) both call `tvbo.run.study.run`, so a run from a shell and a run from a notebook take one path and leave one record. A study that declares `studies:` runs as a tree: every nested study first, each in its own directory, then the holder's own content, then the results manifest the manuscript reads.

Nothing here exits the process. A run that refuses its input or cannot finish raises `StudyRunError` with a message written for the person who asked for the run; `tvbo run` prints that message and exits 1, and the Python API lets it propagate.
"""
