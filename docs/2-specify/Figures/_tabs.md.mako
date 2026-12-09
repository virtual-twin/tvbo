<%doc>
A figure spec as two tabs, the YAML as written and the Python generated from it. A heading is written through an expression because Mako reads a line starting with ## as a comment.

Context Variables:
- yaml: the spec file's text
- python: the Python that builds the same record
</%doc>\
::: {.panel-tabset}

${"###"} YAML

```yaml
${yaml}
```

${"###"} Python

```python
${python}
```

:::
