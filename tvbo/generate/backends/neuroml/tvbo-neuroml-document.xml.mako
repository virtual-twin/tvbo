<?xml version="1.0" encoding="UTF-8"?>
## -*- coding: utf-8 -*-
<%doc>
A NeuroML v2 document: the component types, the components and the network of one model. It holds no simulation, which a LEMS file that includes it states.
</%doc>\
<neuroml xmlns="http://www.neuroml.org/schema/neuroml2"
    xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
    xsi:schemaLocation="http://www.neuroml.org/schema/neuroml2 https://raw.githubusercontent.com/NeuroML/NeuroML2/master/Schemas/NeuroML2/NeuroML_v2.3.1.xsd"
    id="${name}">
% for block in blocks:

${block}
% endfor

</neuroml>
