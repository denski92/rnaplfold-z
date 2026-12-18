"""Figure 1. Schematic of covering windows, null prediction and training."""

from .style import BLUE, EDGE, GRAY, GREEN, ICE, MINT, MIST, RED, ROSE, WHITE, Canvas


def draw():
    c = Canvas(78)
    c.label(0, 2.4, "A   One target interval and its covering windows")
    c.text(177, 2.4, "Interior site, shown schematically", 7.4, GRAY, False, "right")
    regions = [
        (6, 29, MIST, "Context", GRAY),
        (35, 43, ICE, "Upstream flank", BLUE),
        (78, 22, BLUE, r"$[a,b]$, $u$ nt", WHITE),
        (100, 43, ICE, "Downstream flank", BLUE),
        (143, 29, MIST, "Context", GRAY),
    ]
    for x, width, fill, label, color in regions:
        c.box(x, 6.7, width, 6.7, fill)
        c.center(x + width / 2, 10.05, label, 7.6, color, True)
    c.center(2.4, 10.05, "5′", 8, GRAY, True)
    c.center(175.5, 10.05, "3′", 8, GRAY, True)
    for x in [35, 78, 100, 143]:
        c.line(x, 13.4, x, 21, EDGE, 0.6, ":")
    for y, x in [(15.6, 35), (19.6, 78)]:
        c.line(x, y, x + 65, y, GRAY, 1.15)
        c.line(78, y, 100, y, BLUE, 1.9)
        for end in [x, x + 65]:
            c.line(end, y - 1.1, end, y + 1.1, GRAY, 0.75)
    c.text(32.8, 15.7, "First window ($W$ nt)", 7.2, GRAY, False, "right")
    c.text(145.5, 19.5, "Last window ($W$ nt)", 7.2, GRAY)
    c.center(
        89,
        23.9,
        "Only the covering windows contribute to opening energy. Up to 500 nt per side inform the sequence background.",
        7.3,
        GRAY,
    )

    c.box(0.2, 28, 177.6, 8.6, ROSE)
    c.text(2.8, 32.2, "Direct reference", 7.6, RED, True)
    c.text(33, 32.2, r"$K$ dinucleotide shuffles", 7.4, RED)
    c.arrow(69, 32.2, 76, 32.2, RED)
    c.text(79, 32.2, r"Refold $K$ local sequences", 7.4, RED)
    c.arrow(116, 32.2, 122, 32.2, RED)
    c.text(125, 32.2, "Estimate the null at one site", 7.4, RED, True)

    # The fold and the composition model provide separate inputs to z.
    c.box(0.2, 38.3, 177.6, 22.8, ICE)
    c.text(2.8, 43.9, "RNAplfold-Z", 8.4, BLUE, True)
    c.text(2.8, 49.5, "One pass over", 7.3, BLUE)
    c.text(2.8, 54.1, "the RNA", 7.3, BLUE)
    c.text(34.5, 44, "Fold the RNA once", 7.6, BLUE, True)
    c.text(34.5, 53.1, "Local composition", 7.35, BLUE, True)
    c.text(34.5, 57.3, "and site geometry", 7.35, BLUE, True)
    for y, label in [
        (44, r"Opening energy  $e_b$"),
        (55.2, r"Ensemble  $\rightarrow$  $\hat{\mu}_b,\,\hat{\sigma}_b$"),
    ]:
        c.arrow(69, y, 75, y, BLUE)
        c.text(78, y, label, 7.8, BLUE)
        c.line(109.5, y, 113, y, BLUE, 1)
    c.line(113, 44, 113, 55.2, BLUE, 1)
    c.arrow(113, 49.6, 119, 49.6, BLUE)
    c.box(120, 39.7, 56, 20, BLUE)
    c.center(148, 44.3, "All eligible intervals", 7.5, WHITE, True)
    c.center(148, 52.4, r"$z_b=(e_b-\hat{\mu}_b)\,/\,\hat{\sigma}_b$", 10.5, WHITE)
    c.label(0, 65.8, "B   Training the five networks")
    c.box(0.2, 69.3, 177.6, 8.4, MINT)
    c.text(2.8, 73.4, "Markov RNAs and permutations", 7.4, GREEN, True)
    c.arrow(58, 73.4, 64, 73.4, GREEN)
    c.text(67, 73.4, "Fold once per RNA and setting", 7.4, GREEN)
    c.arrow(110, 73.4, 116, 73.4, GREEN)
    c.text(119.5, 73.4, "Learn the null mean and log variance", 7.35, GREEN, True)
    return c.fig
