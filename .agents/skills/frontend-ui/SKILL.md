---
name: frontend-ui
description: Design and UX standards for the Plant Leaf Disease diagnostic web app so the demo looks like a real agritech clinical tool rather than generic AI-generated UI.
---

# Anti-Slop Diagnostic Web App Rules

## Visual Direction
- Aesthetic: Clean botanical laboratory tool—off-white canvas (`#F7F9F7`), crisp white cards (`#FFFFFF`), deep forest green primary (`#1B4332`), muted slate text (`#334155`), and semantic amber/crimson badges only for severity levels.
- Strictly banned: neon purple/blue AI gradients, dark-mode hacker themes, stock emoji clutter, and walls of placeholder marketing copy.

## Required Screen Layout (`app/main.py`)
1. **Top Bar:** Project title, model status badge (`CPU Ready`), and a 1-click **"Load Sample Leaf"** selector (at least 3 bundled test leaves so the review panel can test instantly without hunting for photos).
2. **Input Panel:** Drag-and-drop leaf image uploader (`.jpg`, `.png`) with live preview.
3. **Diagnostic Results Grid (3-Column Visual Proof):**
   - Column 1: Original Leaf
   - Column 2: Grad-CAM Attention Heatmap (where the CNN looked)
   - Column 3: OpenCV Lesion Mask (pixels counted for severity)
4. **Metrics Strip:** Predicted Disease, Confidence %, Severity % (Low <15%, Moderate 15–40%, High >40%), and Top-3 class probabilities bar chart.
5. **Verification:** Before declaring the UI finished, launch the app locally and use Playwright MCP to upload a sample leaf and confirm zero console errors and zero broken images.

