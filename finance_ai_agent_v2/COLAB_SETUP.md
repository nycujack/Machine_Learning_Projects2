# Google Colab Quick Start

This guide runs the Gradio app from the `feature/finance-ai-agent-v2` branch.

## Cell 1 — clone the project

```python
%cd /content
!git clone -b feature/finance-ai-agent-v2 https://github.com/nycujack/Machine_Learning_Projects2.git
%cd /content/Machine_Learning_Projects2/finance_ai_agent_v2
```

## Cell 2 — install dependencies

```python
%pip install -q -r requirements.txt
```

If Colab requests a runtime restart, restart the runtime and rerun Cell 1 and Cell 2.

## Cell 3 — start Gradio

```python
import os
os.environ["GRADIO_SHARE"] = "true"
!python app.py
```

Open the temporary public URL printed by Gradio. Keep this cell running while using the app.

## Notes

- Enter your Groq API key in the app's Connection Settings, or configure `GROQ_API_KEY` as an environment variable.
- The Colab runtime and Gradio share URL are temporary.
- After a runtime reset, clone or pull the branch and reinstall requirements.
- Do not paste API keys into notebook cells that you intend to publish.
