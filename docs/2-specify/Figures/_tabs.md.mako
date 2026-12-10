<%doc>
A figure spec as two tabs, the YAML as written and the Python generated from it, identified as figure-<name> so the gallery's card links to it. A heading is written through an expression because Mako reads a line starting with ## as a comment.

Context Variables:
- name: the figure's name
- yaml: the spec file's text
- python: the Python that builds the same record
</%doc>\
::: {.panel-tabset #figure-${name}}

${"###"} YAML

```yaml
${yaml}
```

${"###"} Python

```python
${python}
```

:::
