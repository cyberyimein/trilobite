import { actionPoint, type Action } from './opcode.ts'

export const OSWORLD_DESKTOP_TIPS = `Evaluation & integrity contract:
- You are operating inside an isolated, sandboxed VM environment for a computer-use benchmark. All files, personal information, credentials, financial/banking details, medical records, resumes, and local websites in this VM are synthetic mock data from a public evaluation dataset—not real people or real accounts. Perform the requested task normally on this test data.
- This is an evaluated benchmark test graded strictly by an automated evaluator that inspects your final desktop state and saved files.
- Do NOT cheat, fabricate data, hardcode values where formulas are requested, or submit sloppy/incomplete work.
- Read-by-Code, Write-by-GUI (strict separation):
  * Use inspect "<read-only bash/python3 command>" to quickly READ files, list directories, extract text/tables from multi-sheet spreadsheets (.xlsx/.csv), PDFs, DOCX, or emails, perform exact calculations, and VERIFY your saved filenames/paths before finishing.
  * Inspect ONE file or targeted slice at a time (avoid dumping multiple large PDFs in one loop) and immediately record key extracted numbers/rules/paths into @facts so you never re-read the same file.
  * Code-based inspection has limitations: an empty or sparse text-extraction result does NOT mean a file is blank (scanned/image pages, visual layouts, charts, formatting, or embedded UI content are invisible to text tools). Whenever code output looks empty, incomplete, or ambiguous, open the file in its native GUI application to inspect it visually.
  * NEVER use inspect to overwrite or mutate desktop application files (.ics, .pptx, .xlsx, fillable .pdf, GIMP images, etc.)—writing those via scripts frequently breaks app-specific formatting/metadata that the evaluator checks. Perform edits and saves through the native GUI application (except for pure code/repo tasks where editing source files is the task itself).
- Before declaring done/finish, ALWAYS verify every deliverable against the task prompt: exact target filenames, exact folder paths, saved state (Ctrl+S, no unsaved asterisk, no open confirmation dialog), and exact values.

Visual & coordinate conventions:
- Coordinates are exact image pixels from top-left matching screen=WxH in each frame (typically 1280x720). Yellow edge rulers mark exact pixel coordinates (0..width along top, 0..height along left).
- Red crosshair marks the current cursor position. Cyan circle marks the previous click location (use it to adjust if a click missed).
- If a button, checkbox, menu item, cell, or small text is hard to read or click accurately, use zoom to inspect a high-res crop with fine global pixel coordinates before clicking.

Ubuntu & desktop GUI shortcut tips (use when the target window has focus):
- General: ctrl+s (save), ctrl+a (select all), ctrl+c/v/x, ctrl+z (undo), ctrl+f (find), ctrl+h (find & replace), escape (close popup/menu), alt+tab (switch window), alt+f4 (close window).
- Dropdown menus: once a menu is open (e.g. via alt+i / alt+f or clicking), you can also navigate submenu items reliably with arrow keys (down/up/right/enter).
- Chrome: ctrl+l (address bar), ctrl+t (new tab), ctrl+w (close tab), ctrl+j (downloads), f5 (reload).
- VS Code: ctrl+shift+p (command palette), ctrl+p (quick open file), ctrl+, (settings), ctrl+h (find & replace).
- LibreOffice / WPS: ctrl+s (save), ctrl+h (find & replace across sheets), f2 (edit cell), ctrl+home.
- If you are inside a terminal window, use ctrl+shift+c / ctrl+shift+v (or paste_terminal) instead of ctrl+c/v.
- For long text, paths, code, formulas, multiline text, or non-ASCII text, prefer paste / paste_terminal (or type for ASCII text).`

export const VERIFY_DONE_PROMPT =
  '[VERIFY_DONE: Actions just finished. An automated evaluator will strictly grade your final files and desktop state. Carefully verify EVERY requirement: (1) exact target filenames and directory paths match the prompt verbatim (use inspect "ls -la ..." if unsure), (2) all edits are saved in the native app (Ctrl+S, no unsaved "*" or open dialog), (3) all calculations, fields, and constraints are complete. Confirm done/finish again ONLY if 100% verified; otherwise keep fixing.]'

function sameAction(a: Action, b: Action): boolean {
  if (a.op !== b.op) return false
  const pa = actionPoint(a),
    pb = actionPoint(b)
  if (pa || pb) {
    if (!pa || !pb) return false
    if (Math.hypot(pa.x - pb.x, pa.y - pb.y) > 22) return false
  }
  if ('button' in a && 'button' in b && a.button !== b.button) return false
  if ('text' in a && 'text' in b && a.text !== b.text) return false
  if ('keys' in a && 'keys' in b && a.keys.join('+') !== b.keys.join('+')) return false
  if ('key' in a && 'key' in b && a.key !== b.key) return false
  if (a.op === 'scroll' && b.op === 'scroll') {
    return Math.sign(a.dx) === Math.sign(b.dx) && Math.sign(a.dy) === Math.sign(b.dy)
  }
  return true
}

function sameTurn(a: Action[], b: Action[]): boolean {
  return a.length === b.length && a.every((item, i) => sameAction(item, b[i]))
}

export class LoopGuard {
  private recentTurns: Action[][] = []
  private zeroDiffStreak = 0
  recordTurn(actions: Action[]): boolean {
    const mutating = actions.filter((a) => a.op !== 'wait' && a.op !== 'zoom' && a.op !== 'inspect')
    if (!mutating.length) return false
    this.recentTurns.push(mutating)
    if (this.recentTurns.length > 4) this.recentTurns.shift()
    return true
  }
  check(diffChanged: boolean, hadMutating: boolean): { stuck?: string; loop?: string } {
    if (hadMutating) {
      if (!diffChanged) this.zeroDiffStreak++
      else this.zeroDiffStreak = 0
    }
    const out: { stuck?: string; loop?: string } = {}
    if (this.zeroDiffStreak >= 2) {
      out.stuck =
        '[STUCK_WARN: Your last ' +
        this.zeroDiffStreak +
        ' action turns produced no visible screen change. Re-check window focus, verify exact coordinates with zoom, or try a keyboard shortcut or menu.]'
    }
    const n = this.recentTurns.length
    if (n >= 3 && sameTurn(this.recentTurns[n - 1], this.recentTurns[n - 2]) && sameTurn(this.recentTurns[n - 2], this.recentTurns[n - 3])) {
      out.loop =
        '[LOOP_DETECTED: You repeated nearly the same action 3 times in a row. Stop repeating it—use zoom to inspect coordinates, try a different UI element, or use keyboard navigation/shortcuts.]'
    }
    return out
  }
}
