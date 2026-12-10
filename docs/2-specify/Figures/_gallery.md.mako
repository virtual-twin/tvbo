<%doc>
The Figures hub's gallery: one card per figure, through the overview cards filter (filters/cards.lua), whose rows are a link, a sentence and a cover.

Context Variables:
- cards: one dict per figure, with the section heading as `heading`, the link to the figure as `href`, the page title as `page` and the thumbnail's data URI as `src`
</%doc>\
::: {.cards}

| Figure | Page | Cover |
|---|---|---|
% for card in cards:
| [${card['heading']}](${card['href']}) | ${card['page']} | ![](${card['src']}) |
% endfor

:::
