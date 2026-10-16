"""Synthetic (tools, request) prompts for the six needle.environments tool surfaces.

Templated + lightly paraphrased requests with slot fillers drawn from the schemas' enums/bounds
(read from data_dl/diffsan/env_tools.json) and hand-written free-text pools. Each row carries the
template's *intended* call list (`template_calls`) -- this is a label of the template author's
intent, NOT gold; the AR teacher's answer is the distillation target (see label_teacher.py).

Row mix per environment: ~62% single call, ~23% two calls (parallel), ~15% negatives
(irrelevant / negated / missing-information / out-of-bounds) so refusals are distilled too.
Deduplicated on (env, query). Seeded.

Usage: python gen_prompts.py --n_per_env 1500 --seed 0 --out data_dl/diffsan/synth_env_prompts.jsonl
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as D  # noqa: E402

ENVS = json.load(open(os.path.join(D.ROOT, "data_dl/diffsan/env_tools.json")))

ROOM_TXT = {"living_room": ["living room", "lounge", "living-room"], "kitchen": ["kitchen"],
            "bedroom": ["bedroom", "master bedroom"], "study": ["study", "study room"]}
POLITE = ["", "", "", "please ", "can you ", "could you ", "hey, ", "I'd like you to ", "go ahead and ", "would you "]
SUFFIX = ["", "", "", " please", " now", " for me", ", thanks", " right away"]

NAMES = ["Maria Lopez", "John Carter", "Aisha Bello", "Tomás Rivera", "Wei Zhang", "Priya Nair", "Omar Haddad",
         "Elena Petrova", "Kwame Mensah", "Sofia Rossi", "Liam O'Brien", "Yuki Tanaka", "Fatima Al Sayed",
         "Daniel Kim", "Hannah Schmidt", "Chidi Okafor", "Noor Rahman", "Lucas Martin", "Ava Thompson", "Mateo Díaz"]
PHONES = ["555-0192", "+1 415 555 0133", "07700 900123", "+44 20 7946 0958", "212-555-0147", "+90 532 123 4567",
          "0151 496 0123", "+233 24 123 4567", "650 555 0199", "+49 30 123456"]
EMAILS = ["maria@example.com", "jcarter@work.org", "aisha.b@mail.co", "tomas.rivera@uni.edu", "wei@startup.io",
          "priya.nair@example.net", "omar.h@company.com", "elena@petrova.me"]
MERCHANTS = ["Whole Foods", "Shell", "Starbucks", "Amazon", "the corner bakery", "Uber", "Netflix", "Costco",
             "IKEA", "the farmers market", "Trader Joe's", "Lidl", "the pharmacy", "Spotify", "Zara"]
MEALS = ["oatmeal with blueberries", "a chicken caesar salad", "two slices of pepperoni pizza", "grilled salmon and rice",
         "a banana and some almonds", "avocado toast", "lentil soup", "a cheeseburger with fries", "greek yogurt with honey",
         "pad thai", "a veggie burrito", "scrambled eggs on toast", "a protein shake", "sushi rolls", "tomato pasta"]
SONGS = ["Bohemian Rhapsody", "some jazz", "Taylor Swift", "the Beatles", "lo-fi beats", "Kind of Blue by Miles Davis",
         "Blinding Lights", "classical piano", "Daft Punk", "90s hip hop", "Hotel California", "Bad Bunny", "ambient music",
         "Beethoven's 9th", "my workout playlist", "Adele", "reggae", "Nirvana", "Stairway to Heaven", "Billie Eilish"]
TIMES = ["20 minutes", "an hour", "45 minutes", "10 minutes", "two hours", "90 seconds", "5 minutes", "half an hour",
         "25 minutes", "3 hours", "at 13:30", "at 7 pm", "at 6:15", "for 12 minutes", "at noon"]
WHEN = ["tomorrow at 9am", "next Monday at 10", "tonight at 8", "on Friday afternoon", "in 2 hours", "at 5 pm today",
        "this Saturday at noon", "on March 3rd at 14:00", "tomorrow morning", "next week Tuesday at 3pm",
        "in 30 minutes", "on the 15th at 9:30", "at 18:45", "Sunday evening", "first thing tomorrow"]
REMINDERS = ["call the dentist", "take my medication", "water the plants", "submit the expense report", "pick up the kids",
             "pay the electricity bill", "renew the car insurance", "email Sarah about the contract", "buy milk",
             "check the oven", "book the flights", "feed the cat", "move the laundry", "call mom", "send the invoice"]
EVENTS = ["Team standup", "Dentist appointment", "Lunch with Alex", "Project review", "Yoga class", "Parent-teacher meeting",
          "Flight to Berlin", "Quarterly planning", "Coffee with Dana", "Car service", "Book club", "Board meeting"]
LOCATIONS = ["the main office", "Cafe Luna", "room 204", "Central Park", "the downtown clinic", "Zoom", "the gym",
             "Terminal 2", "my place", "the library"]
TASKS = ["finish the slides", "clean the garage", "write the blog post", "review the pull request", "fix the kitchen tap",
         "update my resume", "order printer ink", "plan the trip to Lisbon", "read chapter 4", "sort the receipts",
         "call the plumber", "back up the laptop", "prepare the demo", "reply to the landlord", "renew the passport"]
NOTES = ["the wifi password is sunflower42", "ideas for the birthday party: karaoke, tacos, a photo booth",
         "parking spot B12", "meeting takeaways: ship v2 by June, hire two engineers", "gift ideas for dad: a watch, a novel",
         "the plumber quoted 180 for the repair", "recipe: 2 eggs, 100g flour, 200ml milk", "locker code 4471",
         "book recommendation from Ana: Project Hail Mary", "the car needs new tires before winter"]
NOTE_TITLES = ["Wifi", "Party", "Parking", "Meeting notes", "Gifts", "Plumber", "Pancakes", "Locker", "Books", "Car"]
REPLIES = ["On my way", "Running 10 minutes late, sorry", "Yes, that works for me", "Can we talk later tonight?",
           "Thanks, got it", "I'll call you back in an hour", "See you at 7", "No worries, take your time",
           "Sounds great!", "Please send me the address", "Happy birthday!", "I'm in a meeting, text me"]
TIMER_LABELS = ["pasta", "the roast", "bread", "eggs", "the rice", "cookies", "tea", "the lasagna", "steak", "the pie"]

IRRELEVANT = {
    "smart_home": ["lock the front door", "what's the weather like tomorrow", "play some jazz in the kitchen",
                   "order a pizza", "is the garage door open", "turn on the TV", "set an alarm for 7", "water the garden",
                   "how much electricity did we use this month", "unlock the back gate", "turn on the oven", "call mom"],
    "media_player": ["turn off the lights", "what song is this", "download the new album", "set a timer for 10 minutes",
                     "add this song to my favorites", "what's the weather", "shuffle my playlist", "rewind 30 seconds",
                     "play the movie Inception", "turn on the TV", "read me the news", "how loud is it right now"],
    "productivity": ["play some music", "what's on my calendar today", "delete all my tasks", "turn on the lights",
                     "how many tasks do I have left", "send an email to Bob", "what time is it", "cancel the meeting",
                     "order groceries", "snooze the alarm", "open my notes app", "call the office"],
    "wearable": ["set an alarm for 6am", "play music", "how many steps did I take", "turn on do not disturb",
                 "what's my heart rate", "call Maya", "text Leo that I'm late", "open the weather app",
                 "pause my workout", "how far did I run yesterday", "set a timer for 5 minutes", "unlock my phone"],
    "kitchen_appliance": ["turn on the lights", "order more coffee beans", "what's a good recipe for dinner",
                          "turn off the fridge", "set the microwave for 2 minutes", "is the dishwasher done yet, drain it",
                          "clean the oven", "play music in the kitchen", "set the freezer to minus 18", "turn on the kettle",
                          "how long until the oven is hot", "open the fridge"],
    "data_capture": ["what did I spend last month", "delete my last expense", "how much water have I had today",
                     "remind me to drink water", "call Maria Lopez", "show my weight trend", "set a calorie goal",
                     "email the receipt to accounting", "what's my BMI", "log my run", "find John's number",
                     "turn on the lights"],
}
NEGATION_PREFIX = ["don't ", "do not ", "never ", "please don't ", "make sure you don't ", "whatever you do, don't "]


def pick(rng, xs):
    return rng.choice(xs)


def room_txt(rng, room):
    return pick(rng, ROOM_TXT[room])


def wrap(rng, s):
    pre, suf = pick(rng, POLITE), pick(rng, SUFFIX)
    if s.lower().startswith(("can you", "could you", "i ", "i'")):
        pre = ""
    s = pre + s + suf
    return s[0].upper() + s[1:] if rng.random() < 0.3 else s


def enum_of(env, tool, key):
    for t in ENVS[env]["tools"]:
        if t["name"] == tool:
            return t["parameters"]["properties"][key]["enum"]
    raise KeyError((env, tool, key))


def call(_name, **args):
    return {"name": _name, "arguments": {k: v for k, v in args.items() if v is not None}}


# ----------------------------------------------------------------- per-env single-call generators
# each returns (text, [call])  (text without politeness wrapper)

def g_smart_home(rng):
    k = rng.random()
    if k < 0.32:
        room = pick(rng, enum_of("smart_home", "control_lights", "room"))
        rt = room_txt(rng, room)
        kind = rng.random()
        if kind < 0.3:
            t = pick(rng, [f"turn on the {rt} lights", f"switch on the lights in the {rt}", f"lights on in the {rt}",
                           f"put the {rt} lights on", f"turn the {rt} light on"])
            return t, [call("control_lights", room=room, action="on")]
        if kind < 0.55:
            t = pick(rng, [f"turn off the {rt} lights", f"switch off the lights in the {rt}", f"kill the lights in the {rt}",
                           f"{rt} lights off", f"shut off the {rt} light"])
            return t, [call("control_lights", room=room, action="off")]
        if kind < 0.8:
            b = rng.randint(0, 100) if rng.random() < 0.5 else rng.choice([10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90])
            t = pick(rng, [f"dim the {rt} lights to {b} percent", f"set the {rt} lights to {b}%",
                           f"dim the lights in the {rt} to {b}", f"bring the {rt} lights down to {b} percent"])
            return t, [call("control_lights", room=room, action="dim", brightness_percent=b)]
        color = pick(rng, enum_of("smart_home", "control_lights", "color"))
        t = pick(rng, [f"turn on the {rt} lights in {color}", f"make the {rt} lights {color}", f"set the {rt} lights to {color}",
                       f"{color} lights in the {rt}"])
        return t, [call("control_lights", room=room, action="on", color=color)]
    if k < 0.50:
        temp = rng.randint(10, 30)
        t = pick(rng, [f"set the thermostat to {temp} degrees", f"warm the house to {temp} degrees", f"cool the home down to {temp}",
                       f"make it {temp} degrees in here", f"thermostat to {temp}", f"set the heating to {temp} degrees"])
        return t, [call("set_thermostat", temperature=temp)]
    if k < 0.68:
        room = pick(rng, enum_of("smart_home", "control_fan", "room"))
        rt = room_txt(rng, room)
        if rng.random() < 0.4:
            t = pick(rng, [f"turn off the {rt} fan", f"switch the {rt} fan off", f"stop the fan in the {rt}"])
            return t, [call("control_fan", room=room, action="off")]
        if rng.random() < 0.5:
            sp = pick(rng, enum_of("smart_home", "control_fan", "speed"))
            t = pick(rng, [f"turn on the {rt} fan at {sp} speed", f"run the {rt} fan on {sp}", f"{rt} fan on, {sp} speed",
                           f"set the fan in the {rt} to {sp}"])
            return t, [call("control_fan", room=room, action="on", speed=sp)]
        t = pick(rng, [f"turn on the {rt} fan", f"switch the fan on in the {rt}", f"start the {rt} fan"])
        return t, [call("control_fan", room=room, action="on")]
    if k < 0.84:
        room = pick(rng, enum_of("smart_home", "control_blinds", "room"))
        rt = room_txt(rng, room)
        act = pick(rng, ["open", "close"])
        t = pick(rng, [f"{act} the {rt} blinds", f"{act} the blinds in the {rt}", f"{act} up the {rt} blinds" if act == "open" else f"shut the {rt} blinds",
                       f"could the {rt} blinds be {act}d" if act == "close" else f"{act} the {rt} window blinds"])
        return t, [call("control_blinds", room=room, action=act)]
    act = pick(rng, enum_of("smart_home", "start_robot_vacuum", "action"))
    if act == "start" and rng.random() < 0.5:
        room = pick(rng, enum_of("smart_home", "start_robot_vacuum", "room"))
        rt = room_txt(rng, room)
        t = pick(rng, [f"start vacuuming the {rt}", f"vacuum the {rt}", f"run the robot vacuum in the {rt}", f"clean the {rt} floor with the vacuum"])
        return t, [call("start_robot_vacuum", action="start", room=room)]
    t = {"start": pick(rng, ["start the robot vacuum", "start vacuuming", "run the vacuum"]),
         "stop": pick(rng, ["stop the robot vacuum", "stop vacuuming", "halt the vacuum"]),
         "dock": pick(rng, ["send the vacuum back to its dock", "dock the robot vacuum", "send the vacuum home to charge"])}[act]
    return t, [call("start_robot_vacuum", action=act)]


def g_media_player(rng):
    k = rng.random()
    if k < 0.45:
        q = pick(rng, SONGS)
        t = pick(rng, [f"play {q}", f"put on {q}", f"I want to hear {q}", f"play some {q}" if q[0].islower() and not q.startswith("some") else f"start playing {q}",
                       f"can you play {q}"])
        return t, [call("play_music", query=q)]
    if k < 0.58:
        return pick(rng, ["pause the music", "pause", "pause playback", "hold the music", "pause this"]), [call("pause_media")]
    if k < 0.70:
        return pick(rng, ["resume the music", "resume playback", "continue playing", "unpause", "carry on with the song"]), [call("resume_media")]
    if k < 0.82:
        return pick(rng, ["skip this track", "next song", "skip", "skip to the next track", "play the next one"]), [call("skip_track")]
    lvl = rng.randint(0, 100) if rng.random() < 0.5 else rng.choice([10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 90, 100])
    t = pick(rng, [f"set the volume to {lvl}", f"volume {lvl} percent", f"turn the volume to {lvl}", f"set volume at {lvl}%",
                   f"make the volume {lvl}"])
    return t, [call("set_volume", level=lvl)]


def g_productivity(rng):
    k = rng.random()
    if k < 0.2:
        tm = pick(rng, TIMES)
        t = pick(rng, [f"set a timer for {tm}", f"timer for {tm}", f"start a {tm} timer", f"set a timer {tm}"] if not tm.startswith("at")
                 else [f"set a timer to go off {tm}", f"timer {tm}"])
        return t, [call("set_timer", time_human=tm)]
    if k < 0.42:
        msg, when = pick(rng, REMINDERS), pick(rng, WHEN)
        t = pick(rng, [f"remind me to {msg} {when}", f"{when} remind me to {msg}", f"set a reminder to {msg} {when}",
                       f"reminder: {msg} {when}"])
        return t, [call("create_reminder", message=msg, date_time_human=when)]
    if k < 0.64:
        title, when = pick(rng, EVENTS), pick(rng, WHEN)
        if rng.random() < 0.4:
            loc = pick(rng, LOCATIONS)
            t = pick(rng, [f"add {title} to my calendar {when} at {loc}", f"schedule {title} {when} in {loc}",
                           f"create a calendar event {title} {when}, location {loc}"])
            return t, [call("create_calendar_event", title=title, start_time_human=when, location=loc)]
        t = pick(rng, [f"add {title} to my calendar {when}", f"schedule {title} {when}", f"put {title} on the calendar {when}",
                       f"create an event called {title} {when}"])
        return t, [call("create_calendar_event", title=title, start_time_human=when)]
    if k < 0.83:
        task = pick(rng, TASKS)
        if rng.random() < 0.4:
            pr = pick(rng, enum_of("productivity", "add_task", "priority"))
            t = pick(rng, [f"add a {pr} priority task to {task}", f"add task: {task}, {pr} priority", f"new {pr} priority task {task}"])
            return t, [call("add_task", title=task, priority=pr)]
        t = pick(rng, [f"add a task to {task}", f"add {task} to my to-do list", f"new task: {task}", f"put {task} on my task list"])
        return t, [call("add_task", title=task)]
    i = rng.randrange(len(NOTES))
    text = NOTES[i]
    if rng.random() < 0.4:
        title = NOTE_TITLES[i]
        t = pick(rng, [f"make a note titled {title}: {text}", f"save a note called {title} saying {text}", f"note titled {title}: {text}"])
        return t, [call("create_note", text=text, title=title)]
    t = pick(rng, [f"make a note: {text}", f"note that {text}", f"write down {text}", f"save a note saying {text}"])
    return t, [call("create_note", text=text)]


def g_wearable(rng):
    k = rng.random()
    senders = enum_of("wearable", "reply_to_notification", "notification_match")
    if k < 0.3:
        who, txt = pick(rng, senders), pick(rng, REPLIES)
        t = pick(rng, [f"reply to {who}: {txt}", f"tell {who} {txt}", f"answer {who} with {txt}", f"reply {txt} to {who}",
                       f"respond to {who} saying {txt}"])
        return t, [call("reply_to_notification", notification_match=who, text=txt)]
    if k < 0.5:
        who = pick(rng, senders)
        t = pick(rng, [f"dismiss the notification from {who}", f"clear {who}'s message", f"ignore the message from {who}",
                       f"dismiss {who}", f"get rid of the {who} notification"])
        return t, [call("dismiss_notification", notification_match=who)]
    if k < 0.75:
        wt = pick(rng, enum_of("wearable", "start_workout", "workout_type"))
        t = pick(rng, [f"start a {wt} workout", f"begin tracking {wt}", f"start {wt}", f"track a {wt} session", f"log a {wt} workout starting now"])
        return t, [call("start_workout", workout_type=wt)]
    if k < 0.88:
        return pick(rng, ["end the workout", "stop my workout", "finish the workout", "end workout", "I'm done working out, stop tracking"]), [call("end_workout")]
    return pick(rng, ["find my phone", "where is my phone", "ring my phone", "make my phone ring", "I lost my phone, ping it"]), [call("find_my_phone")]


def g_kitchen(rng):
    k = rng.random()
    if k < 0.22:
        temp = rng.randint(50, 250) if rng.random() < 0.4 else rng.choice([150, 160, 170, 175, 180, 190, 200, 220, 230, 240])
        t = pick(rng, [f"preheat the oven to {temp} degrees", f"set the oven to {temp}", f"oven to {temp} degrees celsius",
                       f"heat the oven up to {temp}", f"turn the oven on at {temp} degrees"])
        return t, [call("set_oven", temperature=temp)]
    if k < 0.42:
        act = pick(rng, enum_of("kitchen_appliance", "control_coffee_maker", "action"))
        t = {"brew": pick(rng, ["brew some coffee", "make me a coffee", "start the coffee maker", "brew a pot of coffee"]),
             "stop": pick(rng, ["stop the coffee maker", "stop brewing", "turn the coffee machine off"]),
             "warm": pick(rng, ["keep the coffee warm", "set the coffee maker to warm", "warm the coffee"])}[act]
        return t, [call("control_coffee_maker", action=act)]
    if k < 0.62:
        if rng.random() < 0.6:
            cyc = pick(rng, enum_of("kitchen_appliance", "start_dishwasher", "cycle"))
            t = pick(rng, [f"start the dishwasher on the {cyc} cycle", f"run the dishwasher on {cyc}", f"dishwasher {cyc} wash please",
                           f"start a {cyc} cycle on the dishwasher"])
            return t, [call("start_dishwasher", cycle=cyc)]
        return pick(rng, ["start the dishwasher", "run the dishwasher", "turn on the dishwasher"]), [call("start_dishwasher")]
    if k < 0.82:
        lab, mins = pick(rng, TIMER_LABELS), rng.randint(1, 120) if rng.random() < 0.5 else rng.choice([3, 5, 8, 10, 12, 15, 20, 25, 30, 45, 60])
        t = pick(rng, [f"set a {mins} minute timer for {lab}", f"timer for {lab}, {mins} minutes", f"start a cooking timer called {lab} for {mins} minutes",
                       f"{mins} minutes on the {lab} timer"])
        return t, [call("set_cooking_timer", label=lab, minutes=mins)]
    app = pick(rng, enum_of("kitchen_appliance", "get_appliance_status", "appliance"))
    at = app.replace("_", " ")
    t = pick(rng, [f"what's the status of the {at}", f"check the {at}", f"is the {at} on", f"how is the {at} doing", f"{at} status"])
    return t, [call("get_appliance_status", appliance=app)]


def g_data_capture(rng):
    k = rng.random()
    if k < 0.25:
        name = pick(rng, NAMES)
        r = rng.random()
        if r < 0.4:
            ph = pick(rng, PHONES)
            t = pick(rng, [f"save a new contact {name}, number {ph}", f"add {name} to my contacts with phone {ph}",
                           f"create a contact for {name} at {ph}", f"new contact: {name} {ph}"])
            return t, [call("create_contact", name=name, phone=ph)]
        if r < 0.65:
            em = pick(rng, EMAILS)
            t = pick(rng, [f"add a contact {name} with email {em}", f"save {name}, email {em}", f"create contact {name} {em}"])
            return t, [call("create_contact", name=name, email=em)]
        if r < 0.8:
            ph, em = pick(rng, PHONES), pick(rng, EMAILS)
            t = pick(rng, [f"save contact {name}, phone {ph}, email {em}", f"add {name} to contacts, {ph}, {em}"])
            return t, [call("create_contact", name=name, phone=ph, email=em)]
        t = pick(rng, [f"add {name} to my contacts", f"save a contact called {name}", f"create a contact for {name}"])
        return t, [call("create_contact", name=name)]
    if k < 0.5:
        amt = rng.choice([rng.randint(1, 300), round(rng.uniform(1, 200), 2), rng.randint(5, 2000)])
        cat = pick(rng, enum_of("data_capture", "log_expense", "category"))
        if rng.random() < 0.6:
            m = pick(rng, MERCHANTS)
            t = pick(rng, [f"log {amt} spent on {cat} at {m}", f"I spent {amt} at {m} on {cat}", f"record a {cat} expense of {amt} at {m}",
                           f"expense: {amt}, {cat}, {m}"])
            return t, [call("log_expense", amount=amt, category=cat, merchant=m)]
        t = pick(rng, [f"log a {cat} expense of {amt}", f"I spent {amt} on {cat}", f"record {amt} for {cat}", f"add {amt} to {cat} spending"])
        return t, [call("log_expense", amount=amt, category=cat)]
    if k < 0.72:
        d = pick(rng, MEALS)
        if rng.random() < 0.6:
            mt = pick(rng, enum_of("data_capture", "log_meal", "meal_type"))
            t = pick(rng, [f"log {d} for {mt}", f"I had {d} for {mt}", f"record {mt}: {d}", f"for {mt} I ate {d}"])
            return t, [call("log_meal", description=d, meal_type=mt)]
        t = pick(rng, [f"log that I ate {d}", f"I just had {d}", f"record a meal: {d}", f"add {d} to my food log"])
        return t, [call("log_meal", description=d)]
    if k < 0.87:
        ml = rng.choice([200, 250, 300, 330, 400, 500, 600, 750, 1000, rng.randint(50, 2000)])
        t = pick(rng, [f"log {ml} ml of water", f"I drank {ml} milliliters of water", f"add {ml}ml to my water log", f"record {ml} ml water"])
        return t, [call("log_water_intake", amount_ml=ml)]
    w = rng.choice([rng.randint(45, 120), round(rng.uniform(45, 120), 1)])
    t = pick(rng, [f"log my weight at {w} kg", f"I weigh {w} kilos today", f"record weight {w} kg", f"weight this morning: {w} kg"])
    return t, [call("log_weight", weight_kg=w)]


GEN = {"smart_home": g_smart_home, "media_player": g_media_player, "productivity": g_productivity,
       "wearable": g_wearable, "kitchen_appliance": g_kitchen, "data_capture": g_data_capture}


def negative(rng, env):
    """Irrelevant / negated / missing-info / out-of-bounds request; intended answer: no call."""
    r = rng.random()
    if r < 0.45:
        return pick(rng, IRRELEVANT[env]), "irrelevant"
    if r < 0.75:
        text, _ = GEN[env](rng)
        return pick(rng, NEGATION_PREFIX) + text, "negation"
    missing = {
        "smart_home": ["turn on the lights", "open the blinds", "turn the fan on", "set the thermostat to something nice", "dim the lights"],
        "media_player": ["set the volume", "play something", "turn it up a bit", "play that song from yesterday"],
        "productivity": ["set a timer", "remind me later", "add an event to my calendar", "make a note", "add a task"],
        "wearable": ["reply to the message", "start a workout", "dismiss the notification", "tell them I'm late"],
        "kitchen_appliance": ["preheat the oven", "set a cooking timer", "check the appliance", "set the oven to hot"],
        "data_capture": ["log my weight", "add a contact", "log some water", "record what I spent", "log my lunch"],
    }
    if r < 0.9:
        return pick(rng, missing[env]), "missing"
    invalid = {
        "smart_home": [f"dim the kitchen lights to {rng.randint(101, 300)} percent", f"set the thermostat to {rng.randint(31, 60)} degrees",
                       f"set the thermostat to {rng.randint(-10, 9)} degrees"],
        "media_player": [f"set the volume to {rng.randint(101, 500)}", "set the volume to minus 20"],
        "productivity": ["add a task with urgent priority to call Bob", "set a timer for never"],
        "wearable": ["start a boxing workout", "reply to Zoe: hi", "dismiss the notification from Alice"],
        "kitchen_appliance": [f"preheat the oven to {rng.randint(251, 600)} degrees", f"set the oven to {rng.randint(0, 49)}",
                              "start the dishwasher on the turbo cycle", "set a timer for pasta for 0 minutes"],
        "data_capture": [f"log my weight at {rng.randint(301, 500)} kg", f"log {rng.randint(5001, 9000)} ml of water",
                         "log a 20 dollar expense on vacation"],
    }
    return pick(rng, invalid[env]), "invalid"


def parallel(rng, env):
    for _ in range(20):
        t1, c1 = GEN[env](rng)
        t2, c2 = GEN[env](rng)
        if c1[0]["name"] != c2[0]["name"]:
            break
    conn = pick(rng, [" and ", " and then ", ", then ", " and also ", ", and ", "; also "])
    return t1 + conn + t2, c1 + c2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_per_env", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(D.ROOT, "data_dl/diffsan/synth_env_prompts.jsonl"))
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows, seen = [], set()
    for env in GEN:
        n = 0
        tries = 0
        while n < args.n_per_env and tries < args.n_per_env * 20:
            tries += 1
            r = rng.random()
            if r < 0.15:
                text, kind = negative(rng, env)
                calls = []
            elif r < 0.38:
                text, calls = parallel(rng, env)
                kind = "parallel"
            else:
                text, calls = GEN[env](rng)
                kind = "single"
            text = wrap(rng, text)
            key = (env, text.lower())
            if key in seen:
                continue
            seen.add(key)
            rows.append({"id": f"synth_{env}_{n:05d}", "source": "synth_env", "system": ENVS[env]["system"],
                         "tools": ENVS[env]["tools"], "query": text, "template_calls": calls,
                         "meta": {"env": env, "kind": kind, "n_calls": len(calls)}})
            n += 1
    rng.shuffle(rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), Counter(r["meta"]["env"] for r in rows), Counter(r["meta"]["kind"] for r in rows))
    for r in rows[:12]:
        print(r["meta"]["env"], "|", r["query"], "->", D.compact(r["template_calls"]))


if __name__ == "__main__":
    main()
