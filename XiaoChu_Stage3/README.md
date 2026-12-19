# XiaoChu — Bilingual Chinese Cooking Assistant

**Robotics Dream Keeper Challenge — Winter 2026 | Linhao Zhou**

XiaoChu is an AI-powered cooking assistant developed on the RDK X5. The goal of this project is to make Chinese home cooking easier and more accessible, especially for people unfamiliar with Chinese ingredients and cooking methods.

## From Stage 2 to Stage 3

During development, I reconsidered the original automatic weighing concept, shifted the focus of the vision system to seasoning recognition, and combined 30 built-in recipes with optional AI consultation.

**[Development Process and Design Decisions — Stage 2 to Stage 3](docs/development_process.md)**

## Main Features

- **Bilingual cooking guidance:** XiaoChu supports both Chinese and English, with 30 built-in recipes, ingredient quantity calculation and step-by-step cooking guidance.
- **AI recipe consultation:** For dishes outside the built-in recipe library, XiaoChu can access an external AI service to provide ingredient quantities and cooking instructions.
- **Seasoning recognition:** XiaoChu uses its camera and BPU-accelerated OCR to identify common Chinese seasonings and explain their uses.

## Documentation

- [Quick Start](docs/quick_start.md)
- [Technical Report](docs/technical_report.md)
- [Benchmark Report](docs/benchmark_report.md)

## License

This project is licensed under the Apache-2.0 License.
