<%doc>
The hub's gallery: one card per figure, its thumbnail and the heading of the section that shows it both linking to that section, over the title of the section's page.

Context Variables:
- cards: one dict per figure, in page order, with `src` (the thumbnail as a data URI), `href` (the page and the section's anchor), `heading` (the section's heading) and `page` (the page's title)
</%doc>\
:::: {.grid .figure-gallery}
% for card in cards:

::: {.g-col-12 .g-col-md-6 .g-col-lg-4}
[![](${card['src']}){fig-alt="${card['heading']}"}](${card['href']})

**[${card['heading']}](${card['href']})**${"\\"}
[${card['page']}]{.text-muted .small}
:::
% endfor

::::
