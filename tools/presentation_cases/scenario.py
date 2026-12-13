"""Presentation cases: fixed scenario text and source definitions (data only, no side effects).

FICTIONAL DEMONSTRATION SCENARIOS. The footage, photographs and environmental sounds are genuine recordings from the
public sources listed in SOURCES; the speech recordings and written statements are SYNTHETIC supplementary material
written for these fictional cases and labelled as such everywhere they appear. No person is identified; no guilt is
asserted.
"""
from __future__ import annotations

CASES = {
    "JST": {"investigation_id": "INV-DEMO-JEWELLERY-SHOP-THEFT", "title": "Jewellery Shop Theft",
            "folder": "INVESTIGATE/Jewellery_Shop_Theft"},
    "RB": {"investigation_id": "INV-DEMO-RESIDENTIAL-BURGLARY", "title": "Residential Burglary",
           "folder": "INVESTIGATE/Residential_Burglary"},
}
FIND_CASES = {
    "MK": {"title": "Missing Keys", "folder": "FIND/Missing_Keys"},
    "MW": {"title": "Missing Wallet", "folder": "FIND/Missing_Wallet"},
}

MIXKIT_LICENCE = ("Mixkit Stock Video Free License (free for commercial and non-commercial use, no attribution "
                  "required; must not be redistributed as standalone stock) - https://mixkit.co/license/#videoFree")
CAVIAR_LICENCE = ("EC Funded CAVIAR project/IST 2001 37540 - footage made available for research use; "
                  "cite: http://groups.inf.ed.ac.uk/vision/CAVIAR/CAVIARDATA1/")
ESC50_LICENCE = "ESC-50 (K. J. Piczak, 2015), clips from Freesound.org, CC BY-NC 3.0 - non-commercial use"

# ---- genuine sources (acquired once, hashed, never modified) -------------------------------------------------
MIXKIT = {
    "31372": ("Two thieves recorded on a security camera", "two-thieves-recorded-on-a-security-camera-31372"),
    "31377": ("A man stealthily stealing artifacts from a house", "a-man-stealthily-stealing-artifacts-from-a-house-31377"),
    "31380": ("Mugger opening the lock at night", "mugger-opening-the-lock-at-night-31380"),
    "22026": ("Man checking his wallet on a train", "man-checking-his-wallet-on-a-train-22026"),
    "12877": ("Slow motion offer of house key and handshake", "slow-motion-offer-of-house-key-and-handshake-12877"),
}
COMMONS = {
    "door_lock": "File:Door Lock Forced Entry Split Wood (53036530954).jpg",
    "laptop": "File:Computer mouse laptop and phone on a desk.jpg",
    "necklace": "File:Arc - silver necklace.jpg",
    "keys": "File:KEYS .jpg",
    "wallet": "File:Leather bi-fold wallet by Eugene Pik (2021) 04.jpg",
}
CAVIAR = {
    "LeftBag_PickedUp": "datasets/realworld/caviar/LeftBag_PickedUp/LeftBag_PickedUp.mpg",
    "Browse1": "datasets/realworld/caviar/Browse1/Browse1.mpg",
}
ESC50 = {
    "footsteps": "datasets/realworld/esc50_full/ESC-50-master/audio/1-155858-A-25.wav",
    "dog": "datasets/realworld/esc50_full/ESC-50-master/audio/1-100032-A-0.wav",
}

# ---- synthetic speech (edge-tts, labelled SYNTHETIC) ---------------------------------------------------------
TTS = {
    "JST_owner_call": {
        "voice": "en-IN-NeerjaNeural",
        "text": ("Hello, I am calling from Meera Silver Works on the ground floor of the Lake View office building. "
                 "I want to report a theft. Our courier brought a black bag with twelve silver necklaces at about "
                 "ten past four this afternoon. He put the bag down at the leaflet counter in the lobby while he "
                 "asked for directions. When he turned back, the bag was gone. There is a camera above the lobby. "
                 "Please send someone to collect the recording."),
    },
    "RB_neighbour_note": {
        "voice": "en-IN-PrabhatNeural",
        "text": ("Hi, this is your neighbour from number fourteen. Last night at around half past two I woke up "
                 "because the dog was barking. From my window I saw two people in dark clothes and face coverings "
                 "near your side gate. One of them was carrying a black backpack, and the other one was holding "
                 "something flat, like a laptop. They walked towards the main road and I lost sight of them. "
                 "I did not see their faces. Please call me back when you can."),
    },
}

# ---- written statements (SYNTHETIC, fictional) ----------------------------------------------------------------
WRITTEN = {
    "JST_DOC01_incident_narrative": ("INCIDENT NARRATIVE - Jewellery Shop Theft", [
        "Fictional demonstration case. Prepared for a TRACE-AI college demonstration.",
        "",
        "On Saturday 5 December 2026 at about 16:10 a courier delivering a consignment of twelve silver necklaces "
        "to Meera Silver Works (a fictional jewellery shop on the ground floor of the Lake View office building) "
        "set a black bag down beside the leaflet counter in the building's entrance lobby while asking for "
        "directions.",
        "About twenty seconds later a person walked to the counter, picked up the bag and walked out of the "
        "camera's view towards the lobby exit. The courier reported the bag missing at about 16:25.",
        "The lobby is covered by one ceiling-mounted wide-angle camera (CAM-01). The building manager supplied the "
        "original recording. A second copy of the same recording, later received on a USB drive from a facility "
        "contractor, is shorter than the original and is to be examined for alteration.",
        "Whether the person who picked up the bag is the same person who set it down cannot be determined from "
        "the footage. No person has been identified.",
        "Items reported missing: one black bag containing twelve silver necklaces (see catalogue photograph).",
    ]),
    "JST_DOC02_witness_statement": ("WITNESS STATEMENT - lobby security guard (witness W1)", [
        "Fictional demonstration statement.",
        "",
        "I was on duty at the lobby desk on 5 December 2026 from 14:00. At about 16:10 a man with a black bag "
        "came to the leaflet counter and asked me the way to the jewellery shop. He set the bag down next to "
        "the counter while I pointed to the corridor.",
        "I then answered a telephone call at the desk. When I looked up again the courier was asking where his "
        "bag was. I did not see who took it. I did not see anyone running.",
        "I told the building manager to keep the camera recording. I did not copy or edit the recording myself.",
        "Signed: W1 (lobby security guard), 5 December 2026, 17:05.",
    ]),
    "RB_DOC01_incident_narrative": ("INCIDENT NARRATIVE - Residential Burglary", [
        "Fictional demonstration case. Prepared for a TRACE-AI college demonstration.",
        "",
        "On the night of 4 to 5 December 2026 the occupants of a ground-floor flat were away. In the morning they "
        "found the front door lock forced and a laptop, a mobile phone and other small items missing from the "
        "living-room table.",
        "The flat has three cameras: a side-gate camera, the living-room camera CAM 12 (burned-in clock) and a "
        "stairway camera. CAM 12 shows two people with face coverings in the living room from 02:32:30, putting "
        "items into a black backpack and taking a flat object resembling a laptop. The gate camera shows a "
        "person working on a lock; the stairway camera shows a person carrying a backpack.",
        "A neighbour left a voice message describing two people near the side gate at about 02:30.",
        "A copy of the CAM 12 recording forwarded through a messaging app is about four seconds shorter than "
        "the original and is to be examined for alteration.",
        "No person has been identified. Faces are covered in all footage.",
    ]),
    "RB_DOC02_witness_statement": ("WITNESS STATEMENT - neighbour (witness W2)", [
        "Fictional demonstration statement.",
        "",
        "I live at number 14, next door. On the night of 4 to 5 December 2026 at about 02:30 I woke up because "
        "the dog was barking.",
        "From my bedroom window I saw two people in dark clothes with their faces covered near the side gate of "
        "the flat. One carried a black backpack; the other held something flat, like a laptop.",
        "They walked towards the main road and I lost sight of them. I did not see their faces and I cannot "
        "identify them. I left a voice message for the occupants the next morning.",
        "Signed: W2 (neighbour), 5 December 2026, 09:40.",
    ]),
}

# Scenario-assigned recording start times (fictional; the CAM 12 value matches its burned-in clock overlay).
RECORDED_START = {
    "JST_CAM01_lobby": ("2026-12-05T16:09:40+05:30", "Lake View lobby, leaflet counter"),
    "JST_CAM01_earlier": ("2026-12-05T15:52:00+05:30", "Lake View lobby, leaflet counter"),
    "RB_CAM_gate": ("2026-12-05T02:31:30+05:30", "Flat, side gate"),
    "RB_CAM12_living": ("2026-12-05T02:32:30+05:30", "Flat, living room (CAM 12)"),
    "RB_CAM_stairway": ("2026-12-05T02:33:20+05:30", "Flat, stairway"),
}
