"""
Simple GUI for the ERP Multi‑Agent Copilot.

What it does:
- You type a question and click OK.
- It runs the pipeline (NL → SQL → Data → Insights → Chart).
- If a chart is created, it shows the chart. Otherwise, it shows a text insight.

Notes:
- Uses functions defined in multi_agent_erp.py.
- If Pillow (PIL) isn't installed, the chart is still saved to disk and the path is shown.
"""

import traceback
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

try:
    from PIL import Image, ImageTk  # type: ignore
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False

# Import our pipeline agents
from multi_agent_erp import (
    DEFAULT_CHART_PATH,
    DB_PATH,
    query_agent,
    data_agent,
    analysis_agent,
    visualization_agent,
)


class ERPCopilotGUI(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ERP Copilot")
        self.geometry("840x640")
        self.minsize(720, 520)

        # Question input
        self.question_var = tk.StringVar()

        frm = ttk.Frame(self, padding=10)
        frm.pack(fill=tk.BOTH, expand=True)

        # Top controls
        top = ttk.Frame(frm)
        top.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(top, text="Question:").pack(side=tk.LEFT)
        self.question_entry = ttk.Entry(top, textvariable=self.question_var)
        self.question_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(6, 6))
        self.question_entry.bind("<Return>", lambda e: self.on_run())

        self.ok_btn = ttk.Button(top, text="OK", command=self.on_run)
        self.ok_btn.pack(side=tk.LEFT)

        # Output area
        self.output = tk.Text(frm, height=10, wrap=tk.WORD)
        self.output.pack(fill=tk.BOTH, expand=True)

        # Image area
        self.image_label = ttk.Label(frm)
        self.image_label.pack(pady=8)
        self._image_ref = None  # Keep a ref to avoid GC

        # Footer
        self.status_var = tk.StringVar(value="Ready")
        status = ttk.Label(self, textvariable=self.status_var, anchor=tk.W, relief=tk.SUNKEN)
        status.pack(side=tk.BOTTOM, fill=tk.X)

        # Focus
        self.after(200, lambda: self.question_entry.focus_set())

    def log(self, text: str):
        self.output.insert(tk.END, text + "\n")
        self.output.see(tk.END)

    def clear_output(self):
        self.output.delete("1.0", tk.END)
        self.image_label.configure(image="")
        self._image_ref = None

    def on_run(self):
        q = self.question_var.get().strip()
        if not q:
            messagebox.showinfo("ERP Copilot", "Please enter a question.")
            return

        # Preconditions: make sure DB exists before running
        if not DB_PATH.exists():
            messagebox.showerror(
                "ERP Copilot",
                f"Database not found at\n{DB_PATH}\nRun the DB loader first (src/generate_db.py).",
            )
            return

        self.ok_btn.configure(state=tk.DISABLED)
        self.clear_output()
        self.status_var.set("Running…")

        self.after(50, lambda: self._run_pipeline(q))

    def _run_pipeline(self, question: str):
        try:
            self.log("Generating SQL query…")
            sql = query_agent(question)
            self.log("SQL:\n" + sql)

            self.log("\nQuerying database…")
            cols, rows = data_agent(sql)
            from pandas import DataFrame
            df = DataFrame(rows, columns=cols)
            self.log("First 5 rows:\n" + df.head(5).to_string(index=False))

            self.log("\nGenerating analysis…")
            # Analysis agent will use default model or local fallback internally
            insight = analysis_agent(question, cols, rows)
            self.log("Insight:\n" + insight)

            self.log("\nGenerating chart…")
            chart_path = visualization_agent(cols, rows, chart_file=DEFAULT_CHART_PATH)
            if chart_path and Path(chart_path).exists():
                self._show_chart(Path(chart_path))
            else:
                self.log("No chart generated for this result shape. Showing text insight above.")

            self.status_var.set("Done")
        except Exception as e:
            self.status_var.set("Error")
            traceback.print_exc()
            messagebox.showerror("ERP Copilot", f"An error occurred:\n{e}")
        finally:
            self.ok_btn.configure(state=tk.NORMAL)

    def _show_chart(self, chart_path: Path) -> None:
        """Display chart in the UI if PIL is available; otherwise log the file path."""
        if not PIL_AVAILABLE:
            self.log(f"Chart saved to: {chart_path} (install 'pillow' to preview here)")
            return

        img = Image.open(chart_path)
        # Fit image into window width
        max_w = max(400, min(760, self.winfo_width() - 40))
        scale = min(1.0, max_w / img.width) if img.width else 1.0
        new_size = (int(img.width * scale), int(img.height * scale))
        img = img.resize(new_size, Image.LANCZOS)
        tkimg = ImageTk.PhotoImage(img)
        self.image_label.configure(image=tkimg)
        self._image_ref = tkimg
        self.log(f"Chart shown from: {chart_path}")


def main():
    app = ERPCopilotGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
