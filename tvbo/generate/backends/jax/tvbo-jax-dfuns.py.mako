# -*- coding: utf-8 -*-
<%doc>The derivatives of a model as a jax or numpy function, by the shared `dfun.mako`.</%doc>
<%namespace name="dfun" file="/dfun.mako"/>
${dfun.imports(model=model, fmt=fmt)}

${dfun.full_dfun(model, fmt=fmt, signature='standard')}
