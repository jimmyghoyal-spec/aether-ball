# `reference/` — hand-curated ground truth

Files here are **authored**, not ingested. They are committed to git, reviewed by a
human, and treated as ground truth by every downstream layer.

CLAUDE.md: *do not modify the stadium table without telling me.*

## `stadiums.csv`

**The 30 current parks, populated in Phase 1, plus every venue an earlier season played
in.** Primary source is the MLB Stats API venues endpoint, which publishes the one field
the whole project pivots on.

The historical rows were added on 2026-12-10 by `envbot reference extend --season Y`, which
reads MLB's venue records for that season and appends only venues the season schedule says
hosted a game and the table does not already hold. No existing row was changed. A park a
club used to call home is `former_home_park` (Turner Field, Globe Life Park in Arlington,
the Oakland Coliseum, Steinbrenner Field in 2025), so no club has two homes and a lookup by
team lands on the park it plays in now.

Gaps in those rows, left null under rule 1:

- **Turner Field**: MLB publishes its bearing and elevation and no coordinates, in any
  season's record. Atlanta's 2015-16 home games have no weather until someone sources one.
- **Bristol Motor Speedway** and **London Stadium**: MLB's coordinates are wrong (southern
  Georgia; Trafalgar Square), so they were withheld. The reason is in `source_notes`.
- **Fort Bragg, Monterrey, Sahlen Field, Tokyo, Seoul, Rickwood, Omaha**: no published
  bearing or elevation, so their games carry no wind or carry index.

```
envbot reference list          every park, with the fields that drive features
envbot reference show COL      one park in full, gaps included
envbot reference validate      check the table
envbot reference build         rebuild a candidate from the archived API response
```

`build` is a dry run unless you pass `--write`, and it asks before replacing a populated
table. Review the diff before committing.

### Where each field comes from

| Source | Fields |
|---|---|
| MLB Stats API `/api/v1/venues` | bearing, coordinates, elevation, timezone, roof, surface, capacity, the five distance markers |
| ballparks.com | an independent bearing, used only as a cross-check |
| Not yet sourced | wall heights, foul territory, humidor, opened season |

Raw API responses are archived under `data/raw/mlb_stats_api/` and never modified. The
build step reads the archive, so rebuilding costs no requests.

### `center_field_bearing_deg` — the field that matters most

Compass bearing from home plate toward center field, degrees clockwise from **true**
north. MLB publishes this as `location.azimuthAngle`.

The convention was confirmed against a street grid rather than assumed. Wrigley Field
reads 37°, which puts the left-field line at 352° and the right-field line at 82° —
Waveland Avenue north of left field, Sheffield Avenue east of right field. That is the
real geometry, so the field means what the name suggests.

**Three parks read exactly 0.0**: Chase Field, Progressive Field and Petco Park. That is a
real measurement, not a missing value — those three are documented as the parks with home
plate due north. Zero is also the natural empty value for a float, so anything that
touches this column must preserve the distinction. `tests/test_reference.py` pins it.

**Two bearings are disputed.** Target Field and Tropicana Field disagree with the
cross-check by 39° and 46°. The MLB value is retained and the row is flagged in the
`disputed` column. Resolving them means measuring from an aerial image.

### `todo_verify` versus `disputed`

Two different states, deliberately not merged:

- **`todo_verify`** — the field is **null** because nothing has sourced it. Never fill one
  of these in with a plausible value.
- **`disputed`** — the field **holds a sourced value**, and an independent source
  disagrees. Usable, but a human should adjudicate.

Collapsing them would either hide a real disagreement or throw away a usable value.

### Filling the remaining gaps

Wall heights, foul territory and humidor status are null for all 30 parks. For each cell
you fill:

1. Find a source you can name. Record it in `source_notes`.
2. If you cannot verify it, leave the cell empty and keep the field in `todo_verify`.
3. Never interpolate. A park's elevation is not its city's elevation.

Then run `envbot reference validate`.

### Column reference

| Column | Units | Notes |
|---|---|---|
| `park_id` | — | **Ours, not MLB's.** Frozen at first build; a renamed park keeps its id. |
| `mlb_venue_id` | — | MLB Stats API venue id. The stable join key back to raw. |
| `latitude_deg` | degrees | Positive north. |
| `longitude_deg` | degrees | **Positive east**, so US parks are negative. |
| `elevation_m` | meters | Converted from the API's feet at the boundary. |
| `timezone` | IANA | e.g. `America/Denver`. Never a UTC offset — offsets break at DST. |
| `center_field_bearing_deg` | degrees | See above. |
| `roof_type` | — | `open_air`, `retractable`, `fixed_dome`. |
| `surface` | — | `grass`, `turf`. |
| `lf_line_ft` … `rf_line_ft` | feet | Five posted markers. `lf_ft` and `rf_ft` are sparse extras. |
| `lf_wall_height_ft` … | feet | Unsourced. |
| `todo_verify` | — | Pipe-separated fields that are null pending a source. |
| `disputed` | — | Pipe-separated fields where sources disagree. |
| `source_notes` | — | Provenance, per row. |

### Two things the markers are not

They are **five points on a curve, not the curve**. The fence distance at an arbitrary
spray bearing is not derivable from them, and that is a Phase 6 sourcing problem.

And a **power alley may be deeper than center field**. Six parks are like this, including
Oracle Park, whose right-center Triples Alley is 415 ft against a 391 ft center field. A
validation rule requiring center to be the deepest point would reject six correct parks.


## `aero_fit.json`

The measured drag and lift coefficients, with their provenance and their validation.

Not a citation. Extracted from 658,252 pitches of the 2026 season by the method in Hall and
Nathan (2009), using this project's own per-game air density rather than a nominal one.

Read the `validation` block before trusting anything downstream of it, and the `drag.domain`
and `drag.outside_domain` fields before using an absolute batted-ball distance. The short
version: the pitch-trajectory reproduction is excellent, the absolute batted-ball distance
is biased long, and the carry index is a ratio that survives the difference.

Regenerating this file means refitting. The reference ball's backspin in `physics/carry.py`
is stated relative to these coefficients.
