## -*- coding: utf-8 -*-
<%doc>
Shared fragment: LEMS Dimensions & Units
=========================================
Defines all dimensions and units inline so the LEMS file is fully
self-contained — no <Include file="Simulation.xml"/> or similar.
This avoids the jNeuroML double-read bug that occurs when
external NeuroML type files are included.
</%doc>
  <!-- Dimensions -->
  <Dimension name="none"/>
  <Dimension name="time" t="1"/>
  <Dimension name="voltage" m="1" l="2" t="-3" i="-1"/>
  <Dimension name="per_time" t="-1"/>
  <Dimension name="conductance" m="-1" l="-2" t="3" i="2"/>
  <Dimension name="conductanceDensity" m="-1" l="-4" t="3" i="2"/>
  <Dimension name="capacitance" m="-1" l="-2" t="4" i="2"/>
  <Dimension name="specificCapacitance" m="-1" l="-4" t="4" i="2"/>
  <Dimension name="current" i="1"/>
  <Dimension name="resistance" m="1" l="2" t="-3" i="-2"/>
  <Dimension name="concentration" l="-3" n="1"/>
  <Dimension name="substance" n="1"/>
  <Dimension name="charge" t="1" i="1"/>
  <Dimension name="temperature" k="1"/>

  <!-- Units -->
  <Unit symbol="s" dimension="time" power="0"/>
  <Unit symbol="ms" dimension="time" power="-3"/>
  <Unit symbol="us" dimension="time" power="-6"/>
  <Unit symbol="V" dimension="voltage" power="0"/>
  <Unit symbol="mV" dimension="voltage" power="-3"/>
  <Unit symbol="per_s" dimension="per_time" power="0"/>
  <Unit symbol="per_ms" dimension="per_time" power="3"/>
  <Unit symbol="S" dimension="conductance" power="0"/>
  <Unit symbol="mS" dimension="conductance" power="-3"/>
  <Unit symbol="uS" dimension="conductance" power="-6"/>
  <Unit symbol="nS" dimension="conductance" power="-9"/>
  <Unit symbol="pS" dimension="conductance" power="-12"/>
  <Unit symbol="S_per_m2" dimension="conductanceDensity" power="0"/>
  <Unit symbol="S_per_cm2" dimension="conductanceDensity" power="4"/>
  <Unit symbol="mS_per_cm2" dimension="conductanceDensity" power="1"/>
  <Unit symbol="F" dimension="capacitance" power="0"/>
  <Unit symbol="uF" dimension="capacitance" power="-6"/>
  <Unit symbol="nF" dimension="capacitance" power="-9"/>
  <Unit symbol="pF" dimension="capacitance" power="-12"/>
  <Unit symbol="F_per_m2" dimension="specificCapacitance" power="0"/>
  <Unit symbol="uF_per_cm2" dimension="specificCapacitance" power="-2"/>
  <Unit symbol="A" dimension="current" power="0"/>
  <Unit symbol="mA" dimension="current" power="-3"/>
  <Unit symbol="uA" dimension="current" power="-6"/>
  <Unit symbol="nA" dimension="current" power="-9"/>
  <Unit symbol="pA" dimension="current" power="-12"/>
  <Unit symbol="ohm" dimension="resistance" power="0"/>
  <Unit symbol="kohm" dimension="resistance" power="3"/>
  <Unit symbol="Mohm" dimension="resistance" power="6"/>
  <Unit symbol="mol_per_m3" dimension="concentration" power="0"/>
  <Unit symbol="mol_per_cm3" dimension="concentration" power="6"/>
  <Unit symbol="M" dimension="concentration" power="3"/>
  <Unit symbol="mM" dimension="concentration" power="0"/>
  <Unit symbol="degC" dimension="temperature" offset="273.15"/>
  <Unit symbol="K" dimension="temperature" power="0"/>
