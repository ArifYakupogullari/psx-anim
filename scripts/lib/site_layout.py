"""Single source of truth for where everything sits on the shared site.

Metres, Blender axes: +X east, +Y north, +Z up, ground at z = 0.
Origin = centre of the building footprint. Positions follow the site plan in
the shooting script (top-down, north up, not to scale), scaled so the
building is 40 m x 16 m. Where the plan's proportions and the set text
disagree, the text's dimensions win and the plan's arrangement is kept.

STAIR_VIEW picks how the side-scroller (S6 mark C) sees the staircase:
  "north": camera south of the pit looking north, steps 3->6 run west->east
           (left to right on screen). The script's literal wording; the
           building is NOT behind the stairs from this side (it is south-west).
  "south": camera north of the pit looking south, steps 3->6 run east->west,
           so they still climb left to right on screen and the crane, building
           and harbour fog are the parallax layers behind them.
"""
STAIR_VIEW = "south"   # chosen from test renders 2026-12-06: north puts the crane mast in front of step 3

# --- site boundary ----------------------------------------------------------
FENCE = dict(x0=-62.0, x1=50.0, y0=-22.0, y1=27.0)       # fence line
GATE = dict(x0=-36.0, x1=-24.0)                          # gap in the north fence
GATE_LEAVES = (-35.6, -27.6)                             # two 4 m swing leaves
TURNSTILE = (-25.8, 27.0)
WHEEL_WASH = (-30.0, 24.5)
SITE_SIGN = (-42.0, 27.0)

QUAY_EDGE_Y = -25.0          # water starts south of this
WATER_Z = -1.6
STREET = dict(y0=28.5, y1=37.0)

# --- building -----------------------------------------------------------------
BLD = dict(x0=-20.0, x1=20.0, y0=-8.0, y1=8.0)
STOREY_H = 3.3
STOREYS = 6
SLAB_T = 0.3
COL = 0.45
COL_X = [-19.5 + 6.5 * i for i in range(7)]               # ~6.5 m grid along the long axis
COL_Y = [-7.5, 0.0, 7.5]
CORE = dict(x0=13.5, x1=19.5, y0=-6.0, y1=6.0)            # stair + lift + Shaft B
SHAFT_B = dict(x0=16.0, x1=18.0, y0=-1.5, y1=1.5)          # 2 m x 3 m, open upward
LIFT = dict(x0=14.0, x1=16.5, y0=2.0, y1=5.0)
STAIR = dict(x0=14.0, x1=19.0, y0=-5.6, y1=-2.2)
OPEN_STOREYS = (5, 6)          # 1-based: top two storeys have no façade yet
ARGUE_BAY = (-6.5, 0.0)        # S4: the half-built wall bay on the south façade, storey 3 (z 6.6-9.9)
LASSE_COLUMN = (-19.5, 0.0)    # S7: outermost column on the open west edge

# --- scaffolding ----------------------------------------------------------------
SCAF_LIFT = 2.7                # deck spacing; lift 3 = 8.1 m (S4)
SCAF_LIFTS = 7
SCAF_SOUTH_Y = (-8.35, -9.55)  # inner/outer standards
SCAF_EAST_X = (20.35, 21.55)   # second scaffolded façade (the west ground floor stays open, S7)
HOIST = (8.0, -11.2)           # goods hoist mast, south side

# --- crane ------------------------------------------------------------------------
CRANE = (25.0, 0.5)
CRANE_H = 36.0                 # under the jib
CRANE_JIB = 45.0
CRANE_COUNTER = 14.0
CRANE_START_DEG = 160.0        # jib heading at frame 0 (0 = +X), sweeping over the building
CRANE_DEG_PER_FRAME = 0.04     # ~1 revolution per 5 min

# --- cabins (S2, S3) -------------------------------------------------------------
CABIN = dict(L=6.0, W=2.4, H=2.7)
CABINS_X0 = -60.0              # west end
CABINS_Y0 = 14.6               # south side of the south row
CABIN_BASE = 0.2               # on timber blocks
OFFICE = dict(row="south", level=1)    # upper floor, south cabin
STAIR_LANDING_X = (-61.5, -60.0)
FLOOD_MAST = (-45.0, 21.0)
BIKE_RACK = (-52.0, 12.6)

TRUCK_BAYS = [(-37.0 + 4.0 * i, -33.0 + 4.0 * i) for i in range(3)]   # x ranges
TRUCK_BAY_Y = (9.5, 22.0)

# --- laydown yard (S5) --------------------------------------------------------------
YARD = dict(x0=-58.0, x1=-23.0, y0=-18.0, y1=7.0)
PLOTTER_CONTAINER = (-31.5, 5.7)        # 20 ft, open side facing south
PARKED_TRUCK = (-31.0, -7.0)
PALLET = (-50.0, -6.0)
MIXER = (-46.6, -6.2)
SKIP = (-54.0, -14.5)
PAPER_TOWER = (-47.5, -14.5)
PAPER_TOWER_H = 50.0
TOILET = (-57.0, 4.0)

# --- excavation pit (S6) -------------------------------------------------------------
PIT = dict(x0=15.0, x1=45.0, y0=9.0, y1=23.0, depth=3.0, slope=1.0)
STEP_W = 6.0
STEP_RISE = 4.0
STEP_COLORS = {3: (0.12, 0.2, 0.42), 4: (0.18, 0.42, 0.78), 5: (0.1, 0.55, 0.56), 6: (0.32, 0.64, 0.28)}
HYBRID_GREY = (0.55, 0.56, 0.58)


def step_centres():
    """x centre of steps 3..6 (west->east for 'north', east->west for 'south')."""
    cx = (PIT["x0"] + PIT["x1"]) / 2
    xs = [cx + (i - 1.5) * STEP_W for i in range(4)]
    if STAIR_VIEW == "south":
        xs = xs[::-1]
    return dict(zip((3, 4, 5, 6), xs))


PIT_CY = (PIT["y0"] + PIT["y1"]) / 2

# --- drone container (S10) -------------------------------------------------------------
DRONE_CONTAINER = (31.0, -16.0)          # long axis E-W, roll-up door on the north side

# --- harbour approach (S1) -------------------------------------------------------------
OPP_QUAY_Y = -112.0                      # opposite quay edge (about 150 m SW of the site)
S1_CAM = (-96.0, -114.5, 1.65)
WORKBOAT = (-72.0, -106.0)

# --- dollhouse (S8): a separate copy of the building, far from the site ----------------------
DOLLHOUSE_ORIGIN = (0.0, 600.0, 0.0)
