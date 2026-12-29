"""Every panel a figure can draw by name: those tvbo brings, and those a study's code registers (`tvbo.report.figures.registry`)."""

from tvbo.report.figures.blocks import colorbar_panel, equation_panel, legend_panel, table_panel
from tvbo.report.figures.distributions import histogram_panel, joint_density_panel
from tvbo.report.figures.graphs import network_panel, spring_panel
from tvbo.report.figures.registry import CUSTOM_PANELS
from tvbo.report.figures.surfaces import surface_panel, volume_panel

CUSTOM_PANELS.update(
    colorbar=colorbar_panel,
    equation=equation_panel,
    histogram=histogram_panel,
    joint_density=joint_density_panel,
    legend=legend_panel,
    network=network_panel,
    spring=spring_panel,
    surface=surface_panel,
    table=table_panel,
    volume=volume_panel,
)
