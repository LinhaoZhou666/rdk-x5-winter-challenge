# Development roadmap

**Countertop AI assistant for everyday Chinese cooking · Linhao Zhou**

## Starting point

- [x] Boot the RDK X5, connect over Wi-Fi and log in over SSH.
- [x] Display the live stereo feed and run person detection on the X5.
- [x] Publish the project proposal and architecture.

## Development steps

1. **Complete the Stage 2 submission.** Publish the engineering plan and roadmap. Share the links in my Discord thread, save the post link and update the official project showcase through a pull request.
2. **Check the camera and audio.** Position the camera so the scale display stays legible while I pour. Record a voice command using the earphone microphone and play a reply through the speaker.
3. **Implement dish selection and portion calculation.** Test ingredient and seasoning questions for Kung Pao chicken and yuxiang pork. After the cook chooses a dish, calculate quantities from one main ingredient and compare them with the reference recipe.
4. **Read the scale on the X5.** Run digit recognition on the BPU. Compare 20 stable readings with the display, aiming for at least 18 exact matches. Check how the reader handles glare, missing frames and a covered display.
5. **Integrate weighing and speech through ROS 2.** Run both tasks together. Test ten pours with a 20 g water target and aim for at least eight final weights within 18–22 g. Check that the assistant asks the cook to pause if it loses sight of the reading.
6. **Test cooking guidance and feedback.** Ask a question without advancing the recipe. Check that repeated confirmation starts a timer only once. Save a taste preference, reopen the dish and verify that the other recipe keeps its original quantities.
7. **Measure performance and record the demonstration.** Document the model, input size, runtime, BPU execution, frame rate and prompt latency. Record a 3–7 minute video showing the hardware, visible results and at least 30 seconds of continuous AI operation. Identify any manual fallback used.
8. **Publish the results.** Add setup, calibration, launch, shutdown and recovery instructions to the repository. Include dependency versions, license, results and known limitations. Publish the demo, update the Discord thread and showcase profile, and check that all links open while signed out.
