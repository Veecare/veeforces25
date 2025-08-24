import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple, Dict
import random

# =========================================================
# Page Config (set once at import time)
# =========================================================
st.set_page_config(page_title="Newton's Laws of Motion", layout="wide")


# =========================================================
# Drawing Helpers (All diagrams are generated locally)
# =========================================================
def _blank_ax(xlim=(-10, 10), ylim=(-3, 6), title: Optional[str] = None):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=14)
    return fig, ax

def draw_box_on_ground(ax, box_center=(0, 0), w=4, h=1.2):
    x0 = box_center[0] - w/2
    y0 = box_center[1] - h/2
    ax.add_patch(plt.Rectangle((x0, y0), w, h, fc="lightgray", ec="black"))
    ax.hlines(y=y0 - 0.12, xmin=-10, xmax=10, color="saddlebrown", linewidth=2)

def arrow(ax, start, end, text=None, color="black", fontsize=12):
    ax.annotate(
        "" if text else "",
        xy=end, xytext=start,
        arrowprops=dict(facecolor=color, edgecolor=color, arrowstyle="->", mutation_scale=20)
    )
    if text:
        mid = ((start[0]+end[0])/2, (start[1]+end[1])/2)
        ax.text(mid[0], mid[1]+0.28, text, ha="center", va="bottom", fontsize=fontsize, color=color)

# Diagrams for lessons and questions
def draw_inertia_diagram(low_friction=True):
    title = "Inertia: Nearly Frictionless" if low_friction else "Inertia with Friction"
    fig, ax = _blank_ax(ylim=(-3, 3), title=title)
    ax.add_patch(plt.Circle((0, 0), 0.6, fc="lightgray", ec="black"))
    ax.hlines(0, -10, 10, color="brown", linewidth=2, alpha=0.6)
    arrow(ax, (-6, 1.5), (-1, 1.5), "Initial velocity", color="green")
    if low_friction:
        ax.text(0, 2.1, "≈ No friction → constant velocity", ha="center")
    else:
        arrow(ax, (1.2, 1.2), (-2.2, 1.2), "Friction", color="red")
        ax.text(0, 2.1, "Friction slows object → v decreases", ha="center")
    return fig

def draw_fma_diagram(F=20, m=5):
    fig, ax = _blank_ax(ylim=(-3, 3), title="Second Law: F = ma")
    draw_box_on_ground(ax, (0, 0), 4, 1.2)
    arrow(ax, (-3, 0.5), (2.5, 0.5), f"F = {F} N", color="green")
    ax.text(0, -1.5, f"m = {m} kg", ha="center", fontsize=12)
    a = F / m if m != 0 else 0
    arrow(ax, (-1, 2), (2, 2), f"a = {a:.2f} m/s²", color="purple")
    return fig

def draw_action_reaction_diagram(rocket=True):
    fig, ax = _blank_ax(ylim=(-3, 6), title="Third Law: Action–Reaction")
    if rocket:
        ax.add_patch(plt.Rectangle((-0.5, 0), 1, 2.5, fc="lightgray", ec="black"))
        ax.add_patch(plt.Polygon([(-0.5, 2.5), (0.5, 2.5), (0, 3.5)], fc="silver", ec="black"))
        arrow(ax, (0, 0.6), (0, -2), "Action: gas down", color="red")
        arrow(ax, (0, 2.6), (0, 5), "Reaction: rocket up", color="green")
    else:
        ax.add_patch(plt.Circle((-2.5, 0), 0.6, fc="lightgray", ec="black"))
        ax.add_patch(plt.Circle((2.5, 0), 0.6, fc="lightgray", ec="black"))
        arrow(ax, (-1.7, 0.3), (-4.5, 0.3), "Force on left", color="blue")
        arrow(ax, (1.7, -0.3), (4.5, -0.3), "Force on right", color="blue")
        ax.text(0, 1.8, "Equal magnitude, opposite directions", ha="center", fontsize=12)
    return fig

def draw_force_diagram(net_force, applied_force, friction_force, title):
    """Force diagram (fixed: no 'shrink', uses safe arrowstyle)."""
    fig, ax = _blank_ax(ylim=(-2, 4), title=title)
    draw_box_on_ground(ax, (0, 0), 5, 1.2)

    if applied_force != 0:
        arrow(ax, (0, 0), (applied_force/2, 0), f"{applied_force} N", color="green")
    if friction_force > 0:
        arrow(ax, (0, 0.2), (-friction_force/2, 0.2), f"{friction_force} N", color="red")
    if net_force != 0:
        arrow(ax, (0, 0.8), (net_force/2, 0.8), f"Net: {net_force} N", color="blue")
    else:
        ax.text(0, 1.2, "Net Force: 0 N", ha="center", fontsize=14, color="blue")

    return fig

# Extra diagrams for question banks
def L1_img_constant_velocity(): return draw_inertia_diagram(low_friction=True)
def L1_img_friction_slowing():  return draw_inertia_diagram(low_friction=False)
def L1_img_bus_sudden_stop():
    fig, ax = _blank_ax(ylim=(-2, 4), title="Passenger in a Bus (Sudden Stop)")
    ax.add_patch(plt.Rectangle((-5, -1), 10, 2, fc="lightgray", ec="black"))
    ax.add_patch(plt.Circle((0, 0), 0.3, fc="red", ec="black"))
    arrow(ax, (-4, 1.5), (0, 1.5), "Bus moving →", color="green")
    ax.text(3, 1.6, "Brakes applied", fontsize=11)
    return fig
def L1_img_tablecloth_trick():
    fig, ax = _blank_ax(ylim=(-2, 4), title="Tablecloth Trick")
    ax.add_patch(plt.Rectangle((-6, -0.2), 12, 0.4, fc="saddlebrown", ec="black"))
    ax.add_patch(plt.Rectangle((-0.5, 0.2), 1, 1.2, fc="lightgray", ec="black"))
    arrow(ax, (-2, -1), (-5, -1), "Quick pull", color="purple")
    ax.text(0, 2.2, "Dishes tend to remain at rest", ha="center")
    return fig
def L1_img_satellite():
    fig, ax = _blank_ax(ylim=(-3, 6), title="Negligible Forces in Space")
    ax.add_patch(plt.Circle((0, 2), 0.5, fc="lightgray", ec="black"))
    arrow(ax, (-6, 4.5), (-1.2, 4.5), "Constant velocity path", color="green")
    ax.text(0, 0.6, "With negligible forces, motion persists", ha="center")
    return fig

def L2_img_push_different_masses():
    fig, ax = _blank_ax(ylim=(-2, 4), title="Same Force on Different Masses")
    draw_box_on_ground(ax, (-4, 0), 3.5, 1.2); ax.text(-4, -1.5, "m = 2 kg", ha="center")
    draw_box_on_ground(ax, (4, 0), 5, 1.2);  ax.text(4, -1.5, "m = 8 kg", ha="center")
    arrow(ax, (-8, 1.8), (-5.2, 1.8), "F", color="green")
    arrow(ax, (0.8, 1.8), (3.5, 1.8), "F", color="green")
    ax.text(0, 2.5, "Same F → different a", ha="center")
    return fig
def L2_img_tug_of_war_unbalanced():
    fig, ax = _blank_ax(ylim=(-3, 3), title="Unbalanced Forces")
    arrow(ax, (-6, 0.5), (-1, 0.5), "60 N", color="green")
    arrow(ax, (6, -0.5), (2, -0.5), "40 N", color="red")
    ax.text(0, 1.6, "Net = 20 N left → a left", ha="center")
    return fig
def L2_img_net_force_components():
    fig, ax = _blank_ax(ylim=(-2, 4), title="Net Force Components")
    draw_box_on_ground(ax, (0, 0), 4.5, 1.2)
    arrow(ax, (-3, 0.6), (2, 0.6), "Fx = 10 N", color="green")
    arrow(ax, (-0.2, -0.6), (-0.2, -2), "Fy ≈ 0 (level)", color="blue")
    ax.text(0, 2, "a = F_net / m along x", ha="center")
    return fig
def L2_img_mass_acceleration_plot():
    fig, ax = plt.subplots(figsize=(6, 4))
    m = np.array([1, 2, 4, 8, 16]); F = 32; a = F / m
    ax.plot(m, a, marker="o", lw=2)
    ax.set_xlabel("Mass (kg)"); ax.set_ylabel("Acceleration (m/s²)")
    ax.set_title("For Fixed Force (F=32 N), a = F/m"); ax.grid(True)
    return fig
def L2_img_cart_on_track():
    fig, ax = _blank_ax(ylim=(-3, 5), title="Cart on Track (F_net ≠ 0)")
    draw_box_on_ground(ax, (0, 0), 4.5, 1.2)
    arrow(ax, (-3, 1.5), (2.5, 1.5), "F_push = 12 N", color="green")
    arrow(ax, (2.2, 0.4), (-2.2, 0.4), "F_fric = 4 N", color="red")
    ax.text(0, 3.5, "F_net = 8 N → a = F_net/m", ha="center")
    return fig

def L3_img_skater_push(): return draw_action_reaction_diagram(rocket=False)
def L3_img_rocket():      return draw_action_reaction_diagram(rocket=True)
def L3_img_hand_wall():
    fig, ax = _blank_ax(ylim=(-3, 3), title="Hand Pushing Wall")
    ax.add_patch(plt.Rectangle((-5, -2.5), 2, 5, fc="lightgray", ec="black"))
    ax.add_patch(plt.Circle((-1.5, 0), 0.5, fc="red", ec="black"))
    arrow(ax, (-1, 0), (-3.5, 0), "Force on wall", color="green")
    arrow(ax, (-2.2, 0.5), (0.5, 0.5), "Wall on hand", color="blue")
    ax.text(0, 2.0, "Equal magnitude, opposite direction", ha="center")
    return fig
def L3_img_swimmer():
    fig, ax = _blank_ax(ylim=(-3, 4), title="Swimmer Pushing Water")
    ax.add_patch(plt.Circle((-3, 0), 0.5, fc="lightgray", ec="black"))
    arrow(ax, (-2.5, 0.2), (-5.5, 0.2), "Action on water", color="green")
    arrow(ax, (-3.5, -0.2), (-0.5, -0.2), "Reaction on swimmer", color="blue")
    ax.text(0, 2.3, "Swimmer moves opposite to push", ha="center")
    return fig
def L3_img_magnet_carts():
    fig, ax = _blank_ax(ylim=(-3, 3), title="Two Carts with Spring")
    draw_box_on_ground(ax, (-3, 0), 3, 1.2)
    draw_box_on_ground(ax, (3, 0), 3, 1.2)
    arrow(ax, (-1.5, 1.2), (-4.5, 1.2), "Force on left", color="purple")
    arrow(ax, (1.5, 0.8), (4.5, 0.8), "Force on right", color="purple")
    ax.text(0, 2.0, "Equal & opposite interaction forces", ha="center")
    return fig


# =========================================================
# Lesson & Simulations
# =========================================================
def lesson_page():
    st.header("Newton's Laws of Motion")
    st.markdown("""
    We'll explore the **three fundamental laws of motion** through explanations, simulations, and graphs.
    """)

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("1) Newton’s First Law — Inertia")
        st.markdown("""
        - An object at rest stays at rest, and an object in motion continues in a straight line at constant speed, **unless acted upon by a net external force**.
        - This tendency to resist changes in motion is **inertia**.
        """)
        st.pyplot(draw_inertia_diagram(low_friction=True))
        st.caption("With negligible friction, motion persists unchanged.")
        st.pyplot(draw_inertia_diagram(low_friction=False))
        st.caption("With friction, velocity decreases due to a net opposing force.")

    with col2:
        st.subheader("2) Newton’s Second Law — $F = ma$")
        st.markdown("""
        - The acceleration $a$ of an object is proportional to the **net force** $F$ and inversely proportional to its **mass** $m$: $F = ma$.
        """)
        st.pyplot(draw_fma_diagram(F=24, m=6))
        st.caption("For the same force, lighter objects accelerate more; heavier objects less.")

        st.subheader("3) Newton’s Third Law — Action–Reaction")
        st.markdown("""
        - For every action, there is an **equal and opposite reaction**. Forces always occur in pairs acting on **different** bodies.
        """)
        st.pyplot(draw_action_reaction_diagram(rocket=True))
        st.caption("Rocket pushes gas down; gas pushes rocket up with equal magnitude.")

    st.markdown("---")
    st.info("Head to **Simulations** to explore interactively, then try the **Assessments** to check understanding.")


def simulations_page():
    st.header("Interactive Simulations")

    st.subheader("First Law: Net Force on a Box")
    applied_force_sim = st.slider("Applied Force (N)", 0, 20, 6, key="sim_applied")
    friction_force_sim = st.slider("Friction Force (N)", 0, 20, 4, key="sim_friction")
    net_force_sim = applied_force_sim - friction_force_sim

    st.pyplot(draw_force_diagram(net_force_sim, applied_force_sim, friction_force_sim, "Force Diagram"))

    if net_force_sim > 0:
        st.success(f"Net Force = {net_force_sim} N to the right → object accelerates right.")
    elif net_force_sim < 0:
        st.error(f"Net Force = {abs(net_force_sim)} N to the left → object accelerates left.")
    else:
        st.warning("Net Force = 0 N → no acceleration (rest or constant velocity).")

    st.write("---")

    st.subheader("Second Law: Tune Mass & Force")
    mass = st.slider("Mass (kg)", 1, 20, 5, key="sim_mass")
    force = st.slider("Force (N)", 0, 100, 30, key="sim_force")
    acceleration = force / mass if mass != 0 else 0.0
    st.metric("Acceleration", f"{acceleration:.2f} m/s²")

    st.caption("Below: With constant net force, velocity grows linearly with time.")
    time = np.linspace(0, 10, 120)
    velocity = acceleration * time
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(time, velocity, lw=2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Velocity (m/s)")
    ax.set_title("Velocity vs Time (Constant Net Force)")
    ax.grid(True)
    st.pyplot(fig)

    st.write("---")

    st.subheader("Third Law: Action–Reaction Visual")
    option = st.radio("Choose a scenario:", ["Rocket & Exhaust", "Two Skaters"], index=0, horizontal=True)
    if option == "Rocket & Exhaust":
        st.pyplot(draw_action_reaction_diagram(rocket=True))
        st.info("Action: rocket pushes gas down. Reaction: gas pushes rocket up with equal magnitude.")
    else:
        st.pyplot(draw_action_reaction_diagram(rocket=False))
        st.info("Skaters push each other → equal and opposite forces, causing both to accelerate apart.")


# =========================================================
# Assessment Engine (with Randomization)
# =========================================================
@dataclass
class MCQ:
    prompt: str
    options: List[str]  # 4 options
    correct_letter: str  # 'A' | 'B' | 'C' | 'D' (pre-shuffle)
    explanation: str
    image_fn: Optional[Callable[[], Tuple[plt.Figure]]] = None

@dataclass
class OpenQ:
    prompt: str
    keywords: List[str]  # for lightweight feedback
    mark_scheme: str
    image_fn: Optional[Callable[[], Tuple[plt.Figure]]] = None

@dataclass
class LawAssessment:
    name: str
    mcqs: List[MCQ] = field(default_factory=list)
    openqs: List[OpenQ] = field(default_factory=list)

# ---------- Banks (5 MCQs + 5 Open per law) ----------
# Law 1
law1_mcqs = [
    MCQ("A puck slides on nearly frictionless ice. What happens to its velocity?",
        ["It quickly becomes zero.", "It remains constant in magnitude and direction.",
         "It increases exponentially.", "It oscillates back and forth."],
        "B", "With negligible net external force, velocity remains constant (First Law).",
        L1_img_constant_velocity),
    MCQ("A book slides on a rough table after a push. Why does it stop?",
        ["Because objects prefer to be at rest.", "Because friction provides a net force opposite motion.",
         "Because mass disappears over time.", "Because gravity turns off."],
        "B", "Friction is an external force opposite the motion → negative acceleration → stops.",
        L1_img_friction_slowing),
    MCQ("When a bus suddenly stops, passengers lurch forward due to:",
        ["Gravity", "Friction", "Inertia", "Air resistance"],
        "C", "Bodies continue forward while bus decelerates (inertia).", L1_img_bus_sudden_stop),
    MCQ("The tablecloth trick works best when the pull is:",
        ["Slow and gentle", "Upwards", "Quick and horizontal", "In a circular path"],
        "C", "Quick pull minimizes friction time → dishes remain at rest (inertia).", L1_img_tablecloth_trick),
    MCQ("In deep space with negligible forces, an object will:",
        ["Spiral to rest", "Continue at constant velocity", "Speed up spontaneously", "Vibrate randomly"],
        "B", "With no net external force, velocity is constant.", L1_img_satellite),
]
law1_open = [
    OpenQ("Explain why wearing a seatbelt helps in a sudden stop.",
          ["inertia", "net force", "acceleration", "restraint", "momentum"],
          "Seatbelts apply an external force to decelerate your body which otherwise keeps moving forward (inertia). "
          "They increase stopping time/distance, reducing peak acceleration and force on the body.",
          L1_img_bus_sudden_stop),
    OpenQ("Describe what would happen to a curling stone on perfectly frictionless ice.",
          ["constant velocity", "no net force", "inertia", "straight line"],
          "With no net external force, it continues at constant velocity in a straight line indefinitely.",
          L1_img_constant_velocity),
    OpenQ("Why does a heavy crate resist being set into motion more than a light box?",
          ["inertia", "mass", "resist change", "force"],
          "Inertia is proportional to mass. Heavier objects resist changes in motion more; need more force to start moving.",
          lambda: draw_fma_diagram(F=10, m=50)),
    OpenQ("A hockey puck slows down on real ice. Identify the forces causing this change.",
          ["friction", "air drag", "net force", "opposes motion"],
          "Kinetic friction (and air drag) oppose motion, creating a net force opposite velocity → deceleration.",
          L1_img_friction_slowing),
    OpenQ("Explain why a spacecraft drifting in deep space doesn't need engines to keep moving.",
          ["no net force", "constant velocity", "inertia"],
          "Without external forces, it keeps its velocity. Engines are needed only to change velocity.",
          L1_img_satellite),
]

# Law 2
law2_mcqs = [
    MCQ("For the same applied force, which object accelerates more?",
        ["The heavier object", "Both equally", "The lighter object", "Neither"],
        "C", "a = F/m. For the same F, smaller m → larger a.", L2_img_push_different_masses),
    MCQ("Two people pull in opposite directions: 60 N left, 40 N right. What happens?",
        ["No motion", "Accelerate left", "Accelerate right", "Speed remains constant to right"],
        "B", "Net force = 20 N left → acceleration left (assuming unrestrained).", L2_img_tug_of_war_unbalanced),
    MCQ("A 10 N horizontal net force acts on a 5 kg cart. Its acceleration is:",
        ["0.5 m/s²", "2 m/s²", "5 m/s²", "10 m/s²"],
        "B", "a = F/m = 10/5 = 2 m/s².", L2_img_net_force_components),
    MCQ("If F is fixed, how does acceleration vary with mass?",
        ["Directly proportional to mass", "Inversely proportional to mass", "Unrelated", "Proportional to mass squared"],
        "B", "a = F/m → inversely proportional to m.", L2_img_mass_acceleration_plot),
    MCQ("A 2 kg cart with F_push=12 N and friction=4 N. What is a?",
        ["2 m/s²", "3 m/s²", "4 m/s²", "8 m/s²"],
        "C", "F_net = 12 − 4 = 8 N → a = 8/2 = 4 m/s².", L2_img_cart_on_track),
]
law2_open = [
    OpenQ("Explain how doubling the mass affects acceleration if the net force is unchanged.",
          ["a = F/m", "inversely", "half acceleration"],
          "With F fixed, a ∝ 1/m. Doubling mass halves the acceleration.",
          L2_img_mass_acceleration_plot),
    OpenQ("A 10 kg box experiences 30 N right and 10 N left. Find acceleration and direction.",
          ["net = 20 N", "a = 2 m/s²", "right"],
          "F_net = 30 − 10 = 20 N (right). a = F_net/m = 20/10 = 2 m/s² to the right.",
          L2_img_tug_of_war_unbalanced),
    OpenQ("Why does pushing an empty trolley feel easier than a full trolley?",
          ["mass", "inertia", "a = F/m"],
          "Smaller mass → less inertia → for the same push, larger acceleration; or same acceleration needs smaller force.",
          L2_img_push_different_masses),
    OpenQ("Describe the velocity–time graph when a constant net force acts.",
          ["linear", "constant acceleration", "slope"],
          "Constant net force → constant acceleration → velocity increases linearly with time.",
          L2_img_mass_acceleration_plot),
    OpenQ("A 5 kg crate has friction 7 N opposing motion. Push needed for 2 m/s² acceleration?",
          ["F_net=ma", "F_push = F_net + friction", "17 N"],
          "Need F_net = ma = 5×2 = 10 N to the right; add 7 N to overcome friction → F_push = 17 N.",
          L2_img_cart_on_track),
]

# Law 3
law3_mcqs = [
    MCQ("When a skater pushes another, what happens to the forces between them?",
        ["Forces are unequal; heavier skater exerts more force.",
         "Equal in magnitude, opposite in direction.",
         "Only the pushing skater experiences a force.",
         "No forces if they start at rest."],
        "B", "Action–reaction pair: equal magnitude, opposite direction, on different bodies.",
        L3_img_skater_push),
    MCQ("A rocket expels gas downward. The rocket accelerates upward because:",
        ["Gravity reverses direction.",
         "Gas pulls the rocket.",
         "The rocket experiences an equal and opposite force from the expelled gas.",
         "Air pushes the rocket upward only."],
        "C", "Rocket pushes gas down; gas exerts equal and opposite force on rocket.", L3_img_rocket),
    MCQ("When you push a wall, the wall pushes back on your hand with:",
        ["Zero force", "Less force", "Equal force", "More force"],
        "C", "Equal and opposite forces; otherwise your hand would accelerate through the wall.",
        L3_img_hand_wall),
    MCQ("A swimmer moves forward because:",
        ["Water pushes forward on the swimmer as the swimmer pushes water backward.",
         "The swimmer pushes water forward.",
         "No forces act in water.",
         "Gravity pushes the swimmer forward."],
        "A", "Action: push water backward; Reaction: water pushes swimmer forward.",
        L3_img_swimmer),
    MCQ("Two carts interact via a spring. During contact, the forces are:",
        ["Larger on heavier cart.", "Equal magnitude, opposite direction.",
         "Depend only on velocities.", "Zero if total momentum is zero."],
        "B", "Third Law: interaction forces equal and opposite regardless of masses.",
        L3_img_magnet_carts),
]
law3_open = [
    OpenQ("Explain why guns recoil when firing a bullet.",
          ["action", "reaction", "momentum", "equal and opposite"],
          "Gases push bullet forward (action) and gun backward (reaction) with equal magnitude; recoil opposes bullet motion.",
          L3_img_magnet_carts),
    OpenQ("Why do you roll forward on a skateboard when you push the ground backward?",
          ["ground pushes", "reaction", "equal opposite", "acceleration"],
          "Action: you push ground backward; Reaction: ground pushes you forward; wheels reduce opposing friction so you roll.",
          L3_img_skater_push),
    OpenQ("In vacuum, explain thrust without ‘pushing on air’.",
          ["expelled gas", "momentum", "reaction on rocket"],
          "Rocket accelerates by expelling mass backward; the gas exerts equal and opposite force on the rocket → thrust.",
          L3_img_rocket),
    OpenQ("You push a wall and feel your hand compress. Use the third law to explain.",
          ["wall on hand", "equal opposite", "contact force", "deformation"],
          "Your hand exerts force on wall; wall exerts equal and opposite force on your hand, compressing tissues.",
          L3_img_hand_wall),
    OpenQ("Explain swimming propulsion with a simple force diagram.",
          ["push water back", "water pushes forward", "opposite directions"],
          "Arms/legs push water backward (action); water pushes swimmer forward (reaction).",
          L3_img_swimmer),
]

assessments_bank = [
    LawAssessment("Newton's First Law (Inertia)", mcqs=law1_mcqs, openqs=law1_open),
    LawAssessment("Newton's Second Law (F = ma)", mcqs=law2_mcqs, openqs=law2_open),
    LawAssessment("Newton's Third Law (Action–Reaction)", mcqs=law3_mcqs, openqs=law3_open),
]


# =========================================================
# Randomization Utilities
# =========================================================
def shuffle_mcq_options(mcq: MCQ, rng: random.Random):
    """Return (options_shuffled, correct_letter_after_shuffle) while labeling as A-D."""
    options = mcq.options[:]
    rng.shuffle(options)
    letters = ["A", "B", "C", "D"]
    # Map original correct letter to original option:
    original_idx = {"A": 0, "B": 1, "C": 2, "D": 3}[mcq.correct_letter.upper()]
    original_answer_text = mcq.options[original_idx]
    # Find new letter after shuffle:
    new_idx = options.index(original_answer_text)
    new_letter = letters[new_idx]
    return options, new_letter

def get_seed():
    return st.session_state.get("seed", 12345)

def set_seed(seed: int):
    st.session_state["seed"] = seed

def build_randomized_assessments(seed: int):
    rng = random.Random(seed)
    # We randomize the order of laws, MCQs within each law, OpenQs within each law, and the options of each MCQ.
    randomized = []
    for law in assessments_bank:
        mcqs = law.mcqs[:]
        openqs = law.openqs[:]
        rng.shuffle(mcqs)
        rng.shuffle(openqs)
        # Build per-MCQ shuffled options & new correct letter
        mcq_records = []
        for idx, m in enumerate(mcqs, 1):
            opts, new_correct = shuffle_mcq_options(m, rng)
            mcq_records.append({
                "prompt": m.prompt,
                "options": opts,
                "correct": new_correct,
                "explanation": m.explanation,
                "image_fn": m.image_fn
            })
        randomized.append({
            "name": law.name,
            "mcqs": mcq_records,
            "openqs": openqs  # open questions don't need options shuffling
        })
    return randomized

def get_or_init_randomized():
    """Ensure randomized structure is stable for current seed across reruns."""
    seed = get_seed()
    key = f"rand_{seed}"
    if key not in st.session_state:
        st.session_state[key] = build_randomized_assessments(seed)
    return st.session_state[key]

def reset_randomization(new_seed: int):
    set_seed(new_seed)
    # Clear all previous randomizations to rebuild under the new seed
    keys_to_delete = [k for k in st.session_state.keys() if k.startswith("rand_")]
    for k in keys_to_delete:
        del st.session_state[k]


# =========================================================
# Assessment Renderers
# =========================================================
def render_mcq_block(mcq_dict: Dict, idx_prefix: str):
    st.markdown(f"**Q{idx_prefix}: {mcq_dict['prompt']}**")
    if mcq_dict["image_fn"]:
        st.pyplot(mcq_dict["image_fn"]())

    letters = ["A", "B", "C", "D"]
    for i, opt in enumerate(mcq_dict["options"]):
        st.markdown(f"- **{letters[i]}**. {opt}")

    ans = st.text_input("Type your answer (A/B/C/D):", key=f"{idx_prefix}_mcq_ans")
    if st.button("Check", key=f"{idx_prefix}_mcq_btn"):
        if ans.strip().upper() == mcq_dict["correct"].upper():
            st.success("✅ Correct")
        else:
            st.error(f"❌ Incorrect — Correct answer: **{mcq_dict['correct']}**")
        with st.expander("Mark scheme / Explanation"):
            st.write(mcq_dict["explanation"])
    st.write("---")

def render_open_block(openq: OpenQ, idx_prefix: str):
    st.markdown(f"**Q{idx_prefix}: {openq.prompt}**")
    if openq.image_fn:
        st.pyplot(openq.image_fn())

    ans = st.text_area("Type your explanation/working here:", key=f"{idx_prefix}_open_ans")
    if st.button("Check", key=f"{idx_prefix}_open_btn"):
        tokens = ans.lower()
        matched = [k for k in openq.keywords if k.lower() in tokens]
        if matched:
            st.success(f"Good — key ideas mentioned: {', '.join(matched)}")
        else:
            st.warning("Missing key terms. Open the mark scheme for guidance.")
        with st.expander("Mark scheme / Model answer"):
            st.write(openq.mark_scheme)
    st.write("---")


# =========================================================
# Assessments Page (with Randomization Controls)
# =========================================================
def assessment_page():
    st.header("Assessments: 5 MCQs + 5 Conceptual per Law")
    st.markdown("Use the sidebar to **shuffle** question orders and MCQ options with a reproducible seed.")

    # Sidebar controls
    with st.sidebar:
        st.subheader("Randomization Controls")
        seed_in = st.number_input("Seed", min_value=0, max_value=1_000_000_000, value=get_seed(), step=1)
        colA, colB = st.columns(2)
        if colA.button("Apply Seed"):
            reset_randomization(int(seed_in))
        if colB.button("Shuffle Now"):
            reset_randomization(random.randint(0, 1_000_000_000))

        st.caption("Tip: Set a specific seed for a reproducible version for all students, or click **Shuffle Now** to vary questions.")

    randomized = get_or_init_randomized()

    for li, law in enumerate(randomized, start=1):
        with st.expander(f"{li}. {law['name']}", expanded=(li == 1)):
            st.subheader("Multiple-Choice Questions (Type A/B/C/D)")
            for i, q in enumerate(law["mcqs"], start=1):
                render_mcq_block(q, idx_prefix=f"{li}_MCQ_{i}")

            st.subheader("Conceptual Questions (Short Answer)")
            for i, q in enumerate(law["openqs"], start=1):
                render_open_block(q, idx_prefix=f"{li}_OPEN_{i}")


# =========================================================
# Main App
# =========================================================
def main():
    st.title("Forces and Newton's Laws of Motion")

    tab_intro, tab_sim, tab_assess = st.tabs(["Lesson", "Simulations", "Assessments"])

    with tab_intro:
        lesson_page()

    with tab_sim:
        simulations_page()

    with tab_assess:
        assessment_page()


# =========================================================
# Run
# =========================================================
if __name__ == "__main__":
    main()
