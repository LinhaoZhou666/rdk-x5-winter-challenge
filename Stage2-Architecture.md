# System architecture for a countertop Chinese cooking assistant

**Stage 2 design · Linhao Zhou · RDK X5**

## 1. System overview

The cook chooses a dish by voice and can ask about ingredients before deciding to cook. The first demonstration will cover questions about Kung Pao chicken and yuxiang pork, followed by weighing the sauce for the dish that uses it. The cook operates the scale's tare button and pours each ingredient. The assistant watches the display and gives spoken guidance through a speaker.

I have tested the stereo camera feed and person detection on the X5. The scale reader, voice commands, ROS 2 interfaces and performance targets below are proposed for the prototype.

### User workflow

```mermaid
flowchart TD
    a["1. Ask about a dish"] --> b["Explain ingredients and seasonings, discuss additions or substitutions"]
    b -->|"Cook chooses the dish"| c["2. Prepare: weigh one main ingredient or say its weight"]
    c --> d["Scale the ingredients, prepare them, then guide each pour"]
    d -->|"Cook is ready"| e["3. Cook: explain the action, its visible cue and what comes next"]
    e -->|"Question or repeat: stay on this step"| e
    e -->|"Timed simmer"| t["Cook confirms boil and reduced heat, start timer"]
    t -->|"Time is up, ask cook to check"| e
    e -->|"Meal finished"| f["4. Feedback: taste and steps that were hard to judge"]
    f --> g["Save confirmed preferences by dish or guidance needs by skill"]
    g -.->|"Suggest a recipe adjustment next time"| c
    g -.->|"Explain the cue earlier next time"| e
```

A question during cooking gets an immediate answer using the current step. Asking how to judge a reduced sauce leaves the cook at that step. Feedback such as “the pork was too sour” is confirmed and saved for the next preparation of that dish. Ingredient identification can be requested while choosing or preparing a dish; after answering, the assistant resumes the previous task.

## 2. System data flow

```mermaid
flowchart TD
    mic["Microphone"] --> speech["Recognise request"] --> state["Current dish, phase and step"]
    cam["Camera"] --> weight["Read scale display"]
    cam -.-> identify["Label and spice recognition"]
    state --> select["Ingredient questions and dish selection"]
    state --> prep["Portions and pouring cues"]
    state --> steps["Cooking guidance, questions and timers"]
    state --> feedback["Collect and confirm feedback"]
    identify -.-> select
    identify -.-> prep
    weight -->|"Weight and validity"| prep
    db["Local recipes and preferences"] --> select
    db --> prep
    db --> steps
    feedback -->|"Save taste or skill feedback"| db
    select --> out["Speaker"]
    prep --> out
    steps --> out
    feedback -->|"Reply or confirmation"| out
```

Dashed lines mark a planned extension for ingredient questions during dish selection and preparation. Bottle labels would be read as text; loose spices would be assessed by class. Tests with actual bottles and spice samples are needed before relying on identification. If the view is unclear, the cook can read the label or confirm the ingredient.

Consider the moment when the cook pours vinegar. The controller already knows the target range from the selected dish, actual meat weight and any accepted preference. It checks each fresh reading as the weight rises, gives an early cue to slow down and says to stop when the reading enters the range. It waits for the display to settle before confirming the amount. The useful measure is the final weight after the cook stops pouring, including the time the speaker and the cook take to respond.

## 3. Module responsibilities and compute allocation

Selection, cooking steps, timers and feedback are internal modules of cooking_guide. The scale reader and speech input are intended to run concurrently.

| Module | Inputs and outputs | Where it runs | Failure and response |
|---|---|---|---|
| Camera capture | Stereo camera to timestamped left frames | X5 camera pipeline | If frames stop arriving, the controller expires the reading and asks the cook to pause. |
| Scale reader | Image of the scale display to weight, validity and stability | X5 CPU crops the display. A digit recognition model is planned for the X5 BPU. CPU code decodes the digits and decimal point. | Glare, an obscured digit or an ambiguous decimal point makes the reading invalid. Ask the cook to clear the view or speak the stable weight. |
| Voice input | Headset microphone to transcribed request | X5 CPU, initially using a small vocabulary covering the demonstration | Ask for clarification when a dish, number or unit is unclear. Test recognition during speaker playback. |
| Dish selection and session guide | Requests, recipes, weights and the current step to answers and pouring cues | X5 CPU; reads local recipes | Discuss missing and extra ingredients. Wait for dish confirmation before preparation. |
| Cooking steps and timer | Step ID and user question or confirmation to observable cues, next step or timer alert | X5 CPU; manages step ID and timer | If unclear, stay at the same step. Start a simmer timer only once for a confirmed step. |
| Feedback and preferences | Save confirmed feedback by dish or skill; retrieve it at the next relevant decision | X5 CPU and local files | “Too sour” affects the selected dish. “Hard to judge oil temperature” triggers earlier guidance when applicable. Tell the cook if saving fails. |
| Voice output | Prompt to speaker and playback status | X5 CPU and audio output | Give urgent cues priority. Check the speaker with a short audible prompt before a guided pour; suspend pouring guidance if audio output disconnects. |

The prototype will run scale recognition and voice input concurrently. It can calculate recipe ratios, compare a weight with a target and keep a timer on the X5. No off-board service is planned for this demonstration. Bottle-label reading, loose-spice recognition and open-ended recipe dialogue are later extensions to test separately.

## 4. ROS 2 nodes and interfaces

The Stage 1 terminal listed the left-camera topic `/image_left_raw` and its message type. The other four topics are proposed project interfaces. Rates are design targets. Each arrow runs from the publisher to the subscriber.

```mermaid
flowchart TD
    cam["Camera · mipi_cam"] -->|"/image_left_raw"| reader["Scale reader · scale_reader"]
    reader -->|"/scale/reading"| guide["Recipe and session guide · cooking_guide"]
    voice["Speech input · voice_input"] -->|"/cook/request"| guide
    guide -->|"/cook/prompt"| audio["Speech output · voice_output"]
    audio -->|"/cook/playback_active"| voice
```

The cooking_guide node handles dish selection, preparation, cooking steps, timers and preference records. Timer expiry is an internal event. Saving a confirmed preference is a local file write within the same node. The audio nodes use the headset microphone and speaker.

| Topic | Proposed message type | Expected rate | What crosses the interface |
|---|---|---|---|
| `/image_left_raw` | `sensor_msgs/msg/Image` | Design input of 10 frames/s | Camera frame and timestamp. The reader processes the newest available frame. |
| `/scale/reading` | `kitchen_msgs/msg/ScaleReading` (proposed custom message) | Target 5–10 updates/s, including invalid readings | Source image timestamp, net grams, validity and stability. The controller ignores grams whenever validity is false. |
| `/cook/request` | `std_msgs/msg/String` | Once per recognised utterance | Transcript such as “What seasonings do I need?”, “I'm using 500 grams” or “Start the timer.” |
| `/cook/prompt` | `kitchen_msgs/msg/Prompt` (proposed custom message) | On a step change, question or threshold crossing | Text and priority. A stop-pouring cue interrupts a lower-priority explanation. |
| `/cook/playback_active` | `std_msgs/msg/Bool` | At playback start and end | Helps the microphone node reject the assistant's own speech. |

## 5. Prototype validation

- Fix the camera at an oblique angle where my scale digits stay visible with a bowl in place. Lock the scale to grams and include the decimal point in the crop.
- Compare 20 stable readings against the display, with a target of at least 18 exact matches. Cover the display and interrupt the camera stream in separate trials. Both should trigger a pause; a previous good value must never advance the recipe.
- With a 20 g water target, record the time from the triggering frame to the audible cue and the settled weight after stopping. Aim for 18–22 g in at least 8 of 10 pours. Use these measurements to tune the early warning.
- Log the actual frame rate, scale update rate and BPU inference time while the microphone is listening. Stage 1 person detection established camera operation; the scale model and its BPU deployment still need validation.
- Ask a cooking question, request a repeat, and confirm the boil twice. The first two requests should preserve the step, the confirmations should start one timer, and expiry should prompt a check.
- Save “the pork was too sour” and “I struggled with oil temperature.” Start a new session. Check the vinegar suggestion for the same dish and weight, the recipe for a different dish, and the timing of the oil-temperature cue.
