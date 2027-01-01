"""Compositional, balanced visual design-critique dataset builder (v2).

Generates 1,400 unique examples (200 per class across all 7 required classes)
by composing domain-specific building blocks:
    (UI/poster element + observable visual issue + user impact + design context
     + actionable fix + concise summary)

Splits strictly 70% train / 15% val / 15% test grouped by `split_group`
(40 distinct design scenarios per class -> 28 train / 6 val / 6 test groups):
  - train.csv: 980 rows (196 groups)
  - val.csv:   210 rows (42 groups)
  - test.csv:  210 rows (42 groups)
Guarantees zero `split_group` overlap AND zero exact-duplicate `input_text`
overlap across splits.
"""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED_CLASSES: tuple[str, ...] = (
    "typography",
    "colour_contrast",
    "alignment",
    "composition",
    "spacing",
    "visual_hierarchy",
    "accessibility",
)

COLUMNS: tuple[str, ...] = (
    "input_text",
    "issue_label",
    "suggestion",
    "critique_summary",
    "source",
    "split_group",
)

# 40 distinct design artifact / scenario contexts partitioned strictly by split_group
DESIGN_SCENARIOS: tuple[str, ...] = (
    "on a SaaS analytics dashboard",
    "on a university hackathon poster",
    "on a mobile banking onboarding flow",
    "on an e-commerce product detail page",
    "on a conference keynote slide deck",
    "on an editorial portfolio landing page",
    "in a cloud billing settings panel",
    "on a healthcare patient intake form",
    "on a food delivery checkout screen",
    "in a project management kanban board",
    "on a streaming app home carousel",
    "on a travel booking search results page",
    "in a developer API documentation portal",
    "on a fitness tracker weekly summary view",
    "on a nonprofit donation campaign page",
    "on a fintech invoice preview modal",
    "in an LMS student course overview",
    "on a real estate listing comparison grid",
    "on a podcast episode detail screen",
    "in a customer support ticket inbox",
    "on a newsletter subscription banner",
    "on an event ticketing mobile wallet pass",
    "in a team HR directory profile page",
    "on a weather forecast tablet widget",
    "on a restaurant digital menu layout",
    "in a recipe step-by-step reader view",
    "on a startup pricing comparison page",
    "on a cybersecurity alert console",
    "in a museum exhibition brochure layout",
    "on a sports live scoreboard screen",
    "on a career portal job application form",
    "in a smart home device control panel",
    "on a book review community feed",
    "on a sustainability impact report page",
    "in a code review pull request view",
    "on a music festival lineup poster",
    "on a logistics shipment tracking page",
    "in an interactive map filter drawer",
    "on a product release notes changelog",
    "on a webinar registration confirmation page",
)

SOURCES: tuple[str, ...] = (
    "curated_rubric_v2",
    "studio_review_notes",
    "course_25cs2207e_set",
)

# Per-class compositional building blocks:
# elements, (issue_phrase, fix_phrase, summary_phrase), impacts
CLASS_BLOCKS: dict[str, dict[str, list]] = {
    "typography": {
        "elements": [
            "Body paragraphs",
            "Article descriptions",
            "Card copy blocks",
            "Long-form reading text",
            "Section subheadings",
            "Modal descriptions",
            "Feature explanations",
            "Hero taglines",
            "Table numeric cells",
            "Footnote captions",
        ],
        "patterns": [
            ("use a decorative script typeface with uneven strokes",
             "switch to a clean sans-serif font like Inter at 16px with 1.5 line height",
             "switch decorative text to a legible 16px sans-serif font"),
            ("mix three unrelated font families in one view",
             "limit the system to two complementary typefaces across headings and body text",
             "consolidate mixed fonts into a cohesive two-typeface system"),
            ("stretch past 105 characters per line at full width",
             "constrain line width to 55-70 characters for comfortable reading rhythm",
             "narrow text width to 55-70 characters per line"),
            ("have cramped 1.0 line height so lines collide",
             "increase body line height to 1.5x font size for clear vertical breathing room",
             "increase cramped line height to 1.5x for readability"),
            ("are formatted entirely in uppercase letters",
             "convert long text to sentence case and reserve uppercase for short badges",
             "convert all-caps copy to sentence case for faster scanning"),
            ("render in ultralight 200 font weight that fades on laptops",
             "raise paragraph font weight to regular 400 or medium 500 for crisp rendering",
             "increase thin font weight to 400-500 for screen clarity"),
            ("pair two nearly identical sans-serif fonts awkwardly",
             "pair a serif display title with a neutral sans-serif body font for clear distinction",
             "pair clearly distinct heading and body typefaces"),
            ("use proportional digits instead of aligned tabular numerals",
             "enable tabular lining numerals so numeric columns align vertically",
             "enable tabular numerals so figures align cleanly"),
            ("are justified and create wide blank rivers between words",
             "change paragraphs to left-aligned text for even word spacing",
             "switch justified copy to left alignment to remove rivers"),
            ("drop below 11px micro font size and strain the eyes",
             "raise minimum font size to 12px for metadata and 16px for body text",
             "increase tiny font sizes to at least 12px-16px"),
            ("apply overly loose letter spacing across multi-word titles",
             "tighten display heading tracking to -0.02em while keeping body tracking neutral",
             "tighten loose heading letter spacing for word cohesion"),
            ("keep heavy bold styling on almost every second word",
             "reserve bold font weight strictly for short anchor terms and headings",
             "reduce overused bold styling so emphasis stays sharp"),
        ],
        "impacts": [
            "slowing down reading comprehension",
            "creating visual fatigue across long scans",
            "making the voice feel inconsistent",
            "weakening typographic legibility on standard screens",
        ],
    },
    "colour_contrast": {
        "elements": [
            "Muted light-gray body text",
            "White overlay links",
            "Pastel status badges",
            "Secondary icon buttons",
            "Form input borders",
            "Pale placeholder labels",
            "Alert message banners",
            "Dark-mode card surfaces",
            "Active tab indicators",
            "Gradient button labels",
        ],
        "patterns": [
            ("sit over a bright white background with low luminance ratio",
             "darken foreground ink to #334155 so contrast passes the 4.5:1 AA ratio",
             "darken light text to meet the 4.5:1 AA contrast ratio"),
            ("float directly over bright unedited photography",
             "add a 45-60% dark gradient scrim behind text to restore sharp legibility",
             "add a dark gradient scrim behind text on bright images"),
            ("blend softly into nearly matching pastel backgrounds",
             "deepen foreground ink and add a clear 1px contrasting border",
             "deepen pastel foreground tones for clear AA separation"),
            ("nearly disappear against dim charcoal toolbars",
             "lift icon and text luminance to #cbd5e1 to pass the 3:1 UI threshold",
             "brighten muted dark-mode icons to clear 3:1 contrast"),
            ("vanish against subtle off-white panel surfaces",
             "strengthen borders and tones to #64748b so boundaries read immediately",
             "darken faint panel borders to pass 3:1 non-text contrast"),
            ("pair vibrating bright neon hues without neutral separation",
             "separate saturated colors with neutral surfaces and stronger luminance steps",
             "replace vibrating neon pairings with neutral contrast layers"),
            ("use yellow text printed directly over cream fills",
             "pair warm fills with deep charcoal #1f2937 text for reliable readability",
             "switch yellow-on-cream labels to dark charcoal ink"),
            ("rely on five nearly identical shades of pale blue",
             "expand palette luminance steps and hues so every series stands apart",
             "increase luminance steps between similar palette shades"),
            ("merge into the pure black background canvas in dark mode",
             "layer #1e293b cards over #0f172a canvas with subtle hairline borders",
             "separate dark cards from canvas using tonal elevation"),
            ("shift from dark navy to pale aqua behind white text",
             "restrict gradient stops to dark high-contrast hues from #1e3a8a to #1d4ed8",
             "use dark gradient stops behind white button labels"),
            ("appear barely distinguishable from surrounding black prose",
             "brighten inline link tone to #1d4ed8 and include a clear underline cue",
             "brighten dark links and add underlines for contrast"),
            ("drop below 2.5:1 ratio under outdoor sunlight",
             "increase foreground-to-background luminance ratio above 4.5:1 across states",
             "raise luminance ratio above 4.5:1 for outdoor readability"),
        ],
        "impacts": [
            "failing WCAG AA readability checks",
            "making key information hard to distinguish quickly",
            "reducing legibility on dim or sunlit displays",
            "straining viewers during fast scanning",
        ],
    },
    "alignment": {
        "elements": [
            "Card titles and buttons",
            "Form labels and fields",
            "Navigation links and logo",
            "Pricing tier CTAs",
            "KPI metrics and unit labels",
            "Image captions and frames",
            "Table headers and values",
            "Hero text and illustration",
            "Sidebar footer items",
            "Timeline dots and rails",
        ],
        "patterns": [
            ("start at slightly different left pixel edges",
             "snap every item to one shared 24px internal left rail along the grid",
             "snap uneven edges cleanly to a shared left grid rail"),
            ("sit unevenly off-center on the horizontal bar axis",
             "apply vertical center alignment so icons and labels share one midline",
             "vertically center header elements on one horizontal axis"),
            ("mix centered headings above left-aligned column lists",
             "align section headings to the same left column rail as the body below",
             "unify heading and body alignment on one left axis"),
            ("terminate at jagged vertical heights across adjacent columns",
             "use flex-column layout with auto top margin so bottom buttons align flat",
             "align card action buttons along a shared bottom edge"),
            ("drift out of baseline with accompanying text labels",
             "apply baseline alignment so numbers and units rest on one shared floor",
             "baseline-align numbers and labels along one floor"),
            ("ignore the underlying 12-column grid gutters",
             "snap widgets strictly to integer column tracks on a 12-column grid",
             "snap widgets cleanly to integer 12-column grid tracks"),
            ("center text headers over right-aligned numeric values",
             "match table header alignment directly to each column data type",
             "align table headers to match each column data type"),
            ("overhang several pixels past the outer container border",
             "wrap sections inside a shared max-width 1200px container with even margins",
             "lock container widths so margins align across sections"),
            ("indent farther than adjacent callout paragraph edges",
             "normalize left padding so bullets and callouts share one vertical line",
             "normalize list indentation to match paragraph rails"),
            ("miss the vertical connector axis by several pixels",
             "anchor both connector stroke and nodes to one exact center offset",
             "anchor connector rails and nodes to one center axis"),
            ("sit wider than the media frame placed directly above",
             "constrain captions to the exact width of their parent media frame",
             "match caption widths directly to parent image frames"),
            ("offset asymmetrically inside circular badge containers",
             "optically center asymmetric glyphs by 1-2px inside each circular badge",
             "optically center icons inside circular containers"),
        ],
        "impacts": [
            "breaking structural continuity across rows",
            "making the grid feel accidental and sloppy",
            "interrupting smooth vertical eye tracking",
            "causing uneven visual edges between columns",
        ],
    },
    "composition": {
        "elements": [
            "Primary visual content",
            "Hero photography panels",
            "Directional portrait imagery",
            "Multi-band page sections",
            "Background diagonal patterns",
            "Floating decorative stickers",
            "Corner-heavy dashboard panels",
            "Overlapping collage cards",
            "Accent color blocks",
            "Full-screen carousel slides",
        ],
        "patterns": [
            ("pile heavily onto the left half leaving the right side empty",
             "balance visual weight with a 7:5 asymmetric split across both halves",
             "balance lopsided content with a 7:5 asymmetric split"),
            ("compete equally in size and vivid saturation",
             "promote one dominant focal visual and scale supporting items down",
             "establish one dominant visual and downscale secondary media"),
            ("point gaze lines outward away from the canvas center",
             "reposition imagery so visual flow leads inward toward core copy",
             "direct image gaze lines inward toward key copy"),
            ("repeat identical boxy rows from top to bottom",
             "alternate full-bleed bands, split layouts, and card strips for rhythm",
             "vary section layouts to break boxy repetition"),
            ("sit dead-center across a cluttered noisy horizon",
             "reframe on a rule-of-thirds intersection with calm negative space",
             "reframe focal elements using rule-of-thirds balance"),
            ("crowd tightly against the outer canvas borders",
             "add a generous safe-area margin frame around the whole canvas",
             "add a protective outer frame margin around content"),
            ("leave an awkward hollow gap across the middle zone",
             "consolidate corner panels inward around a cohesive central grid",
             "pull corner widgets inward to fill hollow center gaps"),
            ("clash symmetrically with three vivid competing accents",
             "apply the 60-30-10 rule balancing neutral space against 10% accent",
             "apply the 60-30-10 ratio for balanced composition"),
            ("stretch tall portrait photos inside wide landscape frames",
             "match container aspect ratios with object-fit cover and safe cropping",
             "match media aspect ratios to prevent awkward cropping"),
            ("clutter the focal subject with overlapping collage layers",
             "simplify overlaps to one crisp layer so the main subject stays clear",
             "remove noisy overlaps to keep one clear focal frame"),
            ("scatter random filler icons across empty margins",
             "remove decorative filler graphics and embrace intentional negative space",
             "remove filler icons and use clean negative space"),
            ("cover the primary footer confirmation zone on scroll",
             "reserve bottom clearance so floating elements never obscure actions",
             "keep floating overlays clear of core action zones"),
        ],
        "impacts": [
            "making the layout feel lopsided and unfocused",
            "distracting viewers from the central message",
            "creating visual monotony across the canvas",
            "reducing overall balance and aesthetic harmony",
        ],
    },
    "spacing": {
        "elements": [
            "Stacked form inputs",
            "Rounded card text blocks",
            "Adjacent page sections",
            "Primary button groups",
            "Compact pill badge icons",
            "KPI metric tiles",
            "Modal header and body",
            "Mobile outer edges",
            "Table row cells",
            "Wrapped filter chip bars",
        ],
        "patterns": [
            ("sit nearly touching with barely 4px gaps between them",
             "adopt an 8px spacing scale with 16px gaps between sibling items",
             "apply an 8px spacing scale with 16px sibling gaps"),
            ("press directly against borders with zero inner padding",
             "add 20-24px uniform internal padding so content breathes cleanly",
             "add 20-24px internal padding inside bordered containers"),
            ("share the same gap as inner tightly coupled lines",
             "separate outer sections with 48-64px margins to show proximity",
             "increase outer section margins to 48-64px for grouping"),
            ("squeeze right beside paragraphs with no clearance",
             "add at least 24px margin above CTAs and 12px x 24px inner padding",
             "add 24px vertical clearance and generous button padding"),
            ("collide tightly with icons inside small pills",
             "insert 6-8px icon-to-label gap and 6px x 12px pill padding",
             "add 6-8px icon-label gaps inside compact badges"),
            ("use arbitrary pixel gaps like 11px, 19px, and 37px",
             "replace ad-hoc gaps with a consistent 4/8/16/24/32/48px token scale",
             "standardize random gaps onto an 8px token scale"),
            ("push detached helper labels far from their inputs",
             "tighten label-to-input gap to 6-8px while widening section breaks",
             "tighten label-to-input proximity to 6-8px cleanly"),
            ("jam six dense metrics edge to edge with 8px gutters",
             "expand grid gutters from 8px to 24px for effortless scanning",
             "widen cramped tile gutters from 8px to 24px"),
            ("run flush against the phone bezel on narrow screens",
             "apply 16px horizontal viewport safe padding around mobile cards",
             "add 16px outer safe margins on mobile layouts"),
            ("collapse vertically so multi-line rows almost touch",
             "increase cell vertical padding to 12-16px across dense table rows",
             "add 12-16px vertical padding between table rows"),
            ("wrap onto two lines with zero vertical row gap",
             "set explicit horizontal and vertical flex-wrap gap (8px 12px)",
             "add explicit vertical row gaps to wrapped chip rows"),
            ("put more gap below headings than above headings",
             "use 32-40px top margin above headings and 8-12px below headings",
             "place larger margins above headings than below them"),
        ],
        "impacts": [
            "making interfaces feel cramped and noisy",
            "blurring logical grouping between related controls",
            "increasing cognitive load during dense scanning",
            "causing inconsistent vertical rhythm across screens",
        ],
    },
    "visual_hierarchy": {
        "elements": [
            "Headline, subhead, and body",
            "Four solid action buttons",
            "Core summary KPI figures",
            "Loud background artwork",
            "Category metadata pills",
            "Pricing and billing terms",
            "Twelve flat nav links",
            "Card titles over photos",
            "Timestamps and usernames",
            "Multi-series trend lines",
        ],
        "patterns": [
            ("share nearly identical font sizes and visual weights",
             "jump primary headline to 40px bold, keep body 16px, and elevate one CTA",
             "add clear size and weight jumps for focal order"),
            ("compete side by side with equal loud solid prominence",
             "keep one solid primary CTA and demote secondary buttons to outline style",
             "keep one primary button and demote secondary actions"),
            ("hide quietly inside tiny muted footer footnotes",
             "promote critical figures to the top fold at bold 32-36px display scale",
             "promote key metrics boldly into the top fold"),
            ("shout louder than the primary message copy",
             "reduce secondary graphic intensity so dark headlines command first glance",
             "subdue loud decorative visuals behind main headlines"),
            ("visually outweigh the primary titles beneath them",
             "shrink metadata pills to 12px muted text so 24px titles anchor cards",
             "downscale metadata tags so titles lead each card"),
            ("render with identical weight and color emphasis",
             "highlight the primary value boldly while softening secondary details to muted gray",
             "emphasize primary values and mute secondary details"),
            ("list twelve equal-priority choices without grouping",
             "consolidate links into 5-6 clear primary items and group secondary utilities",
             "simplify flat menus into 5-6 prioritized links"),
            ("paint every element in maximum bright brand saturation",
             "reserve saturated brand color for one focal hero band and primary action",
             "save saturated accent color for key focal points"),
            ("look calmer than promotional upsell ribbons nearby",
             "give critical alerts highest visual priority over marketing banners",
             "prioritize critical alerts above promotional ribbons"),
            ("run together as dense walls without subheads or anchors",
             "break prose with descriptive H2/H3 headings, short blocks, and bullets",
             "add descriptive subheads and bullets for scannability"),
            ("make footer signup shout louder than hero signup",
             "tone down lower-page CTAs so the primary hero action leads attention",
             "keep hero CTA stronger than secondary footer prompts"),
            ("highlight every trend line in bright red simultaneously",
             "accent only the primary trend series and mute baselines to cool gray",
             "highlight one focus series while muting baseline lines"),
        ],
        "impacts": [
            "leaving viewers unsure where to look first",
            "diluting emphasis across competing elements",
            "burying high-priority insights beneath noise",
            "slowing down first-glance page comprehension",
        ],
    },
    "accessibility": {
        "elements": [
            "Interactive tab focus rings",
            "Form validation errors",
            "Informative content photos",
            "Mobile touch icon buttons",
            "Semantic heading structure",
            "Placeholder-only form inputs",
            "Continuous pulsing animations",
            "Icon-only delete controls",
            "Color-only status indicators",
            "Open modal dialog overlays",
        ],
        "patterns": [
            ("hide keyboard focus completely via outline none",
             "restore visible :focus-visible rings with 2px offset across controls",
             "restore visible :focus-visible outlines for keyboard users"),
            ("rely purely on red border color with no text cue",
             "pair color with an error icon, clear message, and aria-describedby link",
             "pair error colors with icons and text messages"),
            ("omit descriptive alt attributes for screen readers",
             "add concise alt text to informative images and empty alt for decor",
             "add descriptive alt text for informative images"),
            ("shrink clickable hit regions down to 22px squares",
             "expand interactive touch targets to at least 44x44px minimum size",
             "enlarge touch targets to at least 44x44px minimum"),
            ("skip directly from H1 to H4 purely for styling",
             "keep sequential semantic headings H1 -> H2 -> H3 and style with CSS",
             "maintain sequential heading levels decoupled from CSS"),
            ("lack persistent visible label associations",
             "bind explicit visible label elements using for/id attributes on inputs",
             "associate explicit visible labels with every form input"),
            ("animate endlessly ignoring reduced-motion preferences",
             "respect prefers-reduced-motion to disable or pause continuous motion",
             "respect prefers-reduced-motion for vestibular comfort"),
            ("lack accessible aria-label screen-reader names",
             "add descriptive aria-label text to every icon-only action button",
             "add aria-label names to icon-only interactive controls"),
            ("signal pass or fail using red/green dots alone",
             "combine color with distinct icon shapes and short status text labels",
             "pair status colors with distinct shapes and labels"),
            ("allow keyboard focus to escape behind open overlays",
             "trap focus inside open modals and support Escape-key dismissal",
             "trap keyboard focus in modals with Escape dismissal"),
            ("use clickable generic div wrappers instead of buttons",
             "replace clickable divs with semantic button tags supporting Enter and Space",
             "use semantic button elements for keyboard activation"),
            ("omit captions, transcripts, and pause controls",
             "provide synchronized captions, transcripts, and clear pause controls",
             "add captions, transcripts, and pause controls for media"),
        ],
        "impacts": [
            "blocking keyboard and screen-reader users",
            "creating barriers for color-blind and low-vision users",
            "violating core assistive usability guidelines",
            "making critical flows difficult on touch devices",
        ],
    },
}


def build_rows() -> list[dict[str, str]]:
    """Build 1,400 unique balanced rows (40 groups x 5 composed rows per class)."""
    rows: list[dict[str, str]] = []
    seen_inputs: set[str] = set()

    for label in REQUIRED_CLASSES:
        block = CLASS_BLOCKS[label]
        elements = block["elements"]
        patterns = block["patterns"]
        impacts = block["impacts"]

        for grp_idx, scenario in enumerate(DESIGN_SCENARIOS):
            split_group = f"{label}_s{grp_idx:02d}"
            # Pick 5 distinct deterministic combinations per scenario group
            for local_i in range(5):
                el_idx = (grp_idx * 3 + local_i * 2) % len(elements)
                pat_idx = (grp_idx * 5 + local_i) % len(patterns)
                imp_idx = (grp_idx + local_i * 3) % len(impacts)

                element = elements[el_idx]
                issue_phrase, fix_phrase, summary_phrase = patterns[pat_idx]
                impact = impacts[imp_idx]

                input_text = f"{element} {issue_phrase} {scenario}, {impact}."
                # Guarantee zero exact-duplicate input_text across the whole dataset
                if input_text in seen_inputs:
                    alt_imp = impacts[(imp_idx + 1) % len(impacts)]
                    input_text = f"{element} {issue_phrase} {scenario}, {alt_imp}."
                assert input_text not in seen_inputs, f"Duplicate input_text: {input_text}"
                seen_inputs.add(input_text)

                suggestion = f"{fix_phrase[0].upper()}{fix_phrase[1:]}."
                critique_summary = f"{summary_phrase[0].upper()}{summary_phrase[1:]}."
                source = SOURCES[(grp_idx + local_i) % len(SOURCES)]

                rows.append(
                    {
                        "input_text": input_text,
                        "issue_label": label,
                        "suggestion": suggestion,
                        "critique_summary": critique_summary,
                        "source": source,
                        "split_group": split_group,
                    }
                )
    return rows


def leakage_safe_split(
    rows: list[dict[str, str]],
    seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Stratified 70/15/15 split grouped strictly by split_group."""
    rng = random.Random(seed)
    groups_by_class: dict[str, list[str]] = defaultdict(list)
    seen: set[str] = set()
    for row in rows:
        grp = row["split_group"]
        if grp not in seen:
            seen.add(grp)
            groups_by_class[row["issue_label"]].append(grp)

    train_groups: set[str] = set()
    val_groups: set[str] = set()
    test_groups: set[str] = set()

    for label in REQUIRED_CLASSES:
        grps = sorted(groups_by_class[label])
        rng.shuffle(grps)
        # 40 groups/class -> 28 train (70%), 6 val (15%), 6 test (15%)
        n_total = len(grps)
        n_train = round(n_total * 0.70)
        n_val = round(n_total * 0.15)
        train_groups.update(grps[:n_train])
        val_groups.update(grps[n_train : n_train + n_val])
        test_groups.update(grps[n_train + n_val :])

    assert train_groups.isdisjoint(val_groups), "Leakage between train and val!"
    assert train_groups.isdisjoint(test_groups), "Leakage between train and test!"
    assert val_groups.isdisjoint(test_groups), "Leakage between val and test!"

    train = [r for r in rows if r["split_group"] in train_groups]
    val = [r for r in rows if r["split_group"] in val_groups]
    test = [r for r in rows if r["split_group"] in test_groups]

    train_inputs = {r["input_text"] for r in train}
    val_inputs = {r["input_text"] for r in val}
    test_inputs = {r["input_text"] for r in test}
    assert train_inputs.isdisjoint(val_inputs), "Exact input_text leakage train/val!"
    assert train_inputs.isdisjoint(test_inputs), "Exact input_text leakage train/test!"
    assert val_inputs.isdisjoint(test_inputs), "Exact input_text leakage val/test!"

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def main(output_dir: Path = Path("data/processed"), seed: int = 42) -> None:
    """Generate full compositional dataset and leakage-safe train/val/test splits."""
    rows = build_rows()
    train, val, test = leakage_safe_split(rows, seed=seed)

    _write_csv(output_dir / "module2_critiques.csv", rows)
    _write_csv(output_dir / "train.csv", train)
    _write_csv(output_dir / "val.csv", val)
    _write_csv(output_dir / "test.csv", test)

    train_g = {r["split_group"] for r in train}
    val_g = {r["split_group"] for r in val}
    test_g = {r["split_group"] for r in test}
    print(f"Total rows: {len(rows)} | Classes: {dict(Counter(r['issue_label'] for r in rows))}")
    print(
        f"Splits -> train: {len(train)} ({len(train_g)} groups), "
        f"val: {len(val)} ({len(val_g)} groups), "
        f"test: {len(test)} ({len(test_g)} groups)"
    )
    print("Zero split_group overlap AND zero exact input_text overlap verified across train / val / test.")


if __name__ == "__main__":
    main()
