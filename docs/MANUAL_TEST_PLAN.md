# Kiln Manual Test Plan

**Version:** 0.2.0 (MVP + Full UI)
**Last Updated:** 2026-02-25
**Branch:** `feature/T-033-ui-foundation` (PR #34)

## Prerequisites

1. **Start the backend server:**
   ```bash
   cd /c/dev/KILN && uvicorn kiln_server:app --port 8420
   ```
2. **Start the UI dev server:**
   ```bash
   cd ui && npm run dev
   ```
3. **OR run the Electron app:**
   ```bash
   cd ui && npm run electron:dev
   ```

---

## 1. App Shell & Navigation

### 1.1 Initial Load
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 1.1.1 | App loads | Open http://localhost:5173 (or launch Electron) | App renders with dark background (#0C0E12), nav rail visible on left |
| 1.1.2 | Default route | Navigate to root `/` | Redirects to `/quarry` |
| 1.1.3 | Unknown route | Navigate to `/nonexistent` | Redirects to `/quarry` |
| 1.1.4 | Skip-to-content link | Press Tab once on page load | "Skip to content" link appears (amber, top-left), clicking it focuses the main content area |

### 1.2 Nav Rail
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 1.2.1 | Tool items visible | Inspect nav rail | 4 tool icons: Quarry (Mountain), Forge (Hammer), Foundry (Factory), Hearth (Flame), plus Settings (gear) at bottom |
| 1.2.2 | Click navigation | Click each tool icon | URL changes to `/quarry`, `/forge`, `/foundry`, `/hearth` respectively; correct view loads |
| 1.2.3 | Active indicator | Click Forge | Left amber bar glows next to Forge icon, icon color changes to #D4915C |
| 1.2.4 | Active indicator per tool | Click each tool | Active bar color matches tool identity: Quarry=#7C92A8, Forge=#D4915C, Foundry=#6BA089, Hearth=#D4A058 |
| 1.2.5 | Keyboard Ctrl+1 | Press Ctrl+1 | Navigates to Quarry |
| 1.2.6 | Keyboard Ctrl+2 | Press Ctrl+2 | Navigates to Forge |
| 1.2.7 | Keyboard Ctrl+3 | Press Ctrl+3 | Navigates to Foundry |
| 1.2.8 | Keyboard Ctrl+4 | Press Ctrl+4 | Navigates to Hearth |
| 1.2.9 | Keyboard Ctrl+, | Press Ctrl+, | Navigates to Settings |
| 1.2.10 | Tooltips | Hover each nav item | Tooltip shows tool name + shortcut (e.g. "Quarry (Ctrl+1)") |
| 1.2.11 | Settings icon | Click Settings gear at bottom | Navigates to `/settings`, icon highlighted |
| 1.2.12 | Focus indicators | Tab through nav items | Visible focus ring (ember/orange ring) on each focusable element |

### 1.3 Tool Header
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 1.3.1 | Header renders | Navigate to each tool | Header shows tool icon + name in tool's identity color |
| 1.3.2 | Breadcrumb | In Forge, select a discipline then a tab | Breadcrumb shows: "Discipline Name > Tab Label" |

---

## 2. Quarry (Document Processing)

### 2.1 Backend Connection
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 2.1.1 | Backend not running | Stop server, navigate to /quarry | "Backend server is not running" message with `uvicorn kiln_server:app --port 8420` command displayed |
| 2.1.2 | Auto-reconnect | Start server while on the error screen | Within 2 seconds, switches to Welcome Screen |
| 2.1.3 | Loading state | Navigate to /quarry while backend starting | "Connecting to backend..." message with pulse animation |

### 2.2 Welcome Screen
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 2.2.1 | Renders | Navigate to /quarry with no active project | Welcome screen shows "CHONK" title, "New Project" and "Open Project" buttons |
| 2.2.2 | New Project | Click "New Project" | Project name input appears with Create/Cancel buttons |
| 2.2.3 | Create project | Type name, click Create (or press Enter) | Project created, switches to main Layout view |
| 2.2.4 | Cancel new project | Click "New Project" then Cancel | Returns to welcome buttons |
| 2.2.5 | Open Project | Click "Open Project" (Electron only) | File dialog opens for selecting a project directory |

### 2.3 Main Layout
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 2.3.1 | Layout renders | Create/open a project | Three-panel layout: Sidebar (left), DocumentViewer (center), ChunkPanel (right) |
| 2.3.2 | Sidebar | Inspect left panel | Document list, toolbar controls |
| 2.3.3 | Document upload | Drag PDF onto drop zone (or use upload button) | Document processes and appears in sidebar |
| 2.3.4 | Chunk view | Select a document | Chunks display in right panel with hierarchy |

> **Note:** Quarry's document processing features require the full backend with Docling installed. If testing UI-only, the welcome screen and layout structure can still be verified.

---

## 3. Forge (Curriculum Builder)

### 3.1 Layout
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 3.1.1 | Two-column layout | Navigate to /forge | Left sidebar (240px, "Disciplines" header) + right content area |
| 3.1.2 | Tab bar hidden | No discipline selected | Tab bar does not appear; views show "Select a discipline" prompts |
| 3.1.3 | Tab bar visible | Select a discipline | Tab bar appears with 4 tabs: Discovery, Competencies, Examples, Consistency |
| 3.1.4 | Tab switching | Click each tab | Active tab highlights in forge-heat amber (#D4915C), corresponding view renders |
| 3.1.5 | Default view | Select a discipline for first time | Discovery tab is active by default |

### 3.2 Discipline List (Left Sidebar)
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 3.2.1 | Empty state | Load Forge with no disciplines | "No disciplines yet" message |
| 3.2.2 | New discipline button | Click "+" button | Inline form appears with name input, Create/Cancel buttons, slides down with animation |
| 3.2.3 | Create discipline | Type name, click Create | New discipline added to list with "Draft" badge, 0 competencies, 0 examples, 0% coverage |
| 3.2.4 | Create via Enter | Type name, press Enter | Same as Create button |
| 3.2.5 | Cancel creation | Click Cancel | Form hides, no discipline added |
| 3.2.6 | Select discipline | Click a discipline | Amber indicator bar appears on left edge, background tints amber, tab bar appears |
| 3.2.7 | Status badges | Check badge rendering | Draft=gray (FileEdit icon), Active=amber (Zap icon), Archived=dark gray (Archive icon) |
| 3.2.8 | Coverage bar | Check coverage display | Bar color: green (>=80%), yellow (40-79%), red (<40%) |
| 3.2.9 | Coverage bar width | Check with 0%, 50%, 100% coverage | Bar width matches percentage |
| 3.2.10 | Search filter | Type in "Filter..." input | List filters to matching discipline names (case-insensitive) |
| 3.2.11 | Search no match | Type non-matching text | "No matches" message |
| 3.2.12 | Footer count | Add disciplines | Footer shows "N disciplines" (pluralized correctly) |

### 3.3 Discovery Wizard
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 3.3.1 | No discipline prompt | Deselect discipline, click Discovery tab | "Select a discipline to begin discovery" message |
| 3.3.2 | Phase indicator | Select discipline, open Discovery | 4 phases shown: Scope, Tasks, Expertise, Resources. Scope highlighted in amber |
| 3.3.3 | Demo questions | Open wizard without prior session | 8 demo questions load across 4 phases |
| 3.3.4 | Question counter | View header | Shows "1 / 8" in top-right |
| 3.3.5 | Progress bar | Answer 0 questions | Progress bar at 0%, label shows "0%" |
| 3.3.6 | Type answer | Type text in textarea | Text appears, no character limit enforced |
| 3.3.7 | Next button | Type answer, click "Next" | Answer saved, advances to question 2, phase indicator updates |
| 3.3.8 | Next saves answer | Click Next, then Previous | Previous question shows the saved answer |
| 3.3.9 | Previous button | On question 2+, click Previous | Goes to previous question with saved answer |
| 3.3.10 | Previous disabled | On question 1 | Previous button is dimmed/disabled |
| 3.3.11 | Skip button | Click Skip | Advances without saving answer, no answer stored for that question |
| 3.3.12 | Phase progression | Navigate through questions 1-2 (Scope) to 3 (Tasks) | Phase indicator advances: Scope shows checkmark, Tasks highlights |
| 3.3.13 | Progress bar updates | Answer 4 of 8 questions | Progress bar at 50% |
| 3.3.14 | Last question | On question 8, click Next | Switches to Review screen |
| 3.3.15 | Review screen | Complete all questions | Shows all 8 questions with answers, skipped questions show "Skipped" in yellow |
| 3.3.16 | Review count | Review screen header | Shows "X of 8 questions answered" |
| 3.3.17 | Edit Answers | Click "Edit Answers" on review | Returns to question 1 with all saved answers preserved |
| 3.3.18 | Complete Discovery | Click "Complete Discovery" | Button exists (currently placeholder) |
| 3.3.19 | Phase badge | Check question card | Shows amber "Phase" badge (e.g. "Scope") |

### 3.4 Competency Tree
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 3.4.1 | No discipline prompt | Deselect discipline | "Select a discipline to view competencies" message |
| 3.4.2 | Empty tree | Select discipline with no competencies | "No competencies defined yet" message, "Add Competency" button in header |
| 3.4.3 | Add root competency | Click "Add Competency" | InlineForm appears: name, description, level dropdown, target count |
| 3.4.4 | Create competency | Fill name + description, select level, click "Add" | Competency appears in tree with level badge, coverage bar at 0/target |
| 3.4.5 | Cancel add | Click "Cancel" on inline form | Form disappears, no competency added |
| 3.4.6 | Level badges | Create competencies with each level | Foundation=blue, Intermediate=green, Advanced=yellow, Expert=amber |
| 3.4.7 | Coverage bar colors | Competency with 0/10 examples | Red bar, "0/10" in red text |
| 3.4.8 | Coverage bar green | Competency with 8/10 examples | Green bar, "8/10" in green text |
| 3.4.9 | Hover actions | Hover over a competency | Plus, Pencil, Trash icons appear |
| 3.4.10 | Add child | Click Plus on a competency | InlineForm appears indented one level deeper |
| 3.4.11 | Create child | Fill child form, submit | Child appears nested under parent |
| 3.4.12 | Edit competency | Click Pencil | InlineForm pre-fills with current values |
| 3.4.13 | Update competency | Edit values, click "Update" | Values update in tree |
| 3.4.14 | Delete competency | Click Trash | Competency removed from tree |
| 3.4.15 | Collapse/expand | Click chevron on parent | Children hide/show with animation |
| 3.4.16 | Summary header | Add multiple competencies | Header shows: "N competencies — X/Y examples (Z% coverage)" |
| 3.4.17 | Enter to submit | Type name, press Enter | Form submits |

### 3.5 Example List
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 3.5.1 | No discipline prompt | Deselect discipline | "Select a discipline to view examples" |
| 3.5.2 | Empty state | Discipline with no examples | "No examples yet. Begin elicitation to gather training pairs." |
| 3.5.3 | Table header | With examples present | Column headers: Question, Competency, Status, By |
| 3.5.4 | Example row | Check a row | Shows question preview (truncated), competency name, status badge, contributor name |
| 3.5.5 | Status badges | Check all statuses | Draft=gray (Clock), Approved=green (CheckCircle), Rejected=red (XCircle), Needs Revision=yellow (AlertTriangle) |
| 3.5.6 | Expand example | Click a row | Expands with animation showing: Question, Answer, Context (if present), plus action buttons |
| 3.5.7 | Collapse example | Click expanded row | Collapses back to single row |
| 3.5.8 | Only one expanded | Click row A, then row B | Row A collapses, row B expands |
| 3.5.9 | Approve button | Click "Approve" on expanded example | Example status changes to "approved", green badge |
| 3.5.10 | Reject button | Click "Reject" | Status changes to "rejected", red badge |
| 3.5.11 | Needs Revision | Click "Needs Revision" | Status changes to "needs_revision", yellow badge |
| 3.5.12 | Search | Type in search box | Filters examples by question, answer, or competency name |
| 3.5.13 | Filters toggle | Click "Filters" button | Filter panel slides down with status and competency dropdowns |
| 3.5.14 | Status filter | Select "Approved" from dropdown | Only approved examples shown |
| 3.5.15 | Competency filter | Select a competency | Only examples for that competency shown |
| 3.5.16 | Status counts | Open status dropdown | Each option shows count (e.g. "Draft (5)") |
| 3.5.17 | Count header | Apply filters | Header shows "X of Y examples" |
| 3.5.18 | No filter matches | Search for nonexistent text | "No examples match the current filters" |

### 3.6 Consistency Report
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 3.6.1 | No discipline prompt | Deselect discipline | "Select a discipline to check consistency" |
| 3.6.2 | No check run | Select discipline, open Consistency | "No consistency check run yet" message with file warning icon |
| 3.6.3 | Run Check button | Click "Run Check" | Button shows "Checking..." with spinning RefreshCw icon, disabled during check |
| 3.6.4 | Check completes | Wait 2 seconds | 4 demo issues appear, severity summary shows counts |
| 3.6.5 | Severity summary | After check | 3 colored cards: "1 High" (red), "2 Medium" (yellow), "1 Low" (blue) |
| 3.6.6 | Issue cards | Inspect issues | Each shows: severity icon, type label, severity badge, description |
| 3.6.7 | Expand issue | Click an issue card | Shows "Affected Examples" with IDs and "Suggested Fix" text |
| 3.6.8 | Collapse issue | Click expanded issue | Collapses back |
| 3.6.9 | Last checked | After running check | Header shows "Last checked: [date/time]" |

---

## 4. Foundry (Training & Evaluation)

### 4.1 Layout
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 4.1.1 | Tab bar | Navigate to /foundry | 3 tabs: Training, Evaluation, Diagnostics & Merging |
| 4.1.2 | Tab colors | Click each tab | Active tab highlights in foundry-cast green (#6BA089) |
| 4.1.3 | Default tab | First visit | Training tab is active |
| 4.1.4 | Breadcrumb | Switch tabs | Header breadcrumb updates to match active tab |

### 4.2 Training Panel
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 4.2.1 | Config form | Open Training tab | Form with: Base Model dropdown, Adapter Name input, LoRA Rank input, Epochs input, Learning Rate slider |
| 4.2.2 | Base model options | Open dropdown | Llama 3.1 8B, Mistral 7B v0.3, Phi-3 Mini |
| 4.2.3 | Learning rate slider | Drag slider | Label updates with scientific notation (e.g. "2.0e-4") |
| 4.2.4 | Start Training | Fill config, click "Start Training" | New run appears in Training History with "Running" badge (blue, Play icon) |
| 4.2.5 | Auto-Configure | Click "Auto-Configure" button | Button exists (currently placeholder) |
| 4.2.6 | Run row | Check running run | Shows progress bar (green), percentage, and Cancel (square) button |
| 4.2.7 | Cancel training | Click Cancel (square) icon | Run status changes to "Cancelled" (yellow, AlertCircle) |
| 4.2.8 | Select run | Click a run row | Row highlights with foundry-cast tint |
| 4.2.9 | Empty history | No runs yet | "No training runs yet" message |
| 4.2.10 | Run metadata | Inspect run row | Shows: name, status badge, base model, date |

### 4.3 Evaluation Panel
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 4.3.1 | Run evaluation form | Open Evaluation tab | Dropdown for training run + "Evaluate" button |
| 4.3.2 | No completed runs | No completed training runs | Dropdown shows only "Select a completed training run..." |
| 4.3.3 | Run evaluation | Select completed run, click "Evaluate" | Button changes to "Evaluating...", disabled for 2.5 seconds |
| 4.3.4 | Evaluation completes | Wait for eval | Result appears: overall score (percentage + X/Y correct), model name, competency breakdown |
| 4.3.5 | Score bars | Check competency breakdown | Each competency shows: name, progress bar, X/Y count, rating badge |
| 4.3.6 | Rating badges | Check ratings | Strong=green, Adequate=blue, Weak=red, Untested=gray |
| 4.3.7 | Bar colors | Check bars | >=80% green, 50-79% yellow, <50% red |
| 4.3.8 | History sidebar | After running eval | Left panel shows list with model name, score percentage, date |
| 4.3.9 | Select evaluation | Click an eval in history | Detail panel shows that evaluation's results |
| 4.3.10 | No eval selected | No selection | "Select an evaluation to view results" message |
| 4.3.11 | Empty history | No evaluations | "No evaluations yet" message |

### 4.4 Diagnostics & Merging Panel
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 4.4.1 | Three sections | Open Diagnostics & Merging tab | Training Diagnostics, Model Versions, and Merge Adapters sections with dividers |
| 4.4.2 | Diagnostics form | Check diagnostics | Run selector dropdown + "Analyze" button |
| 4.4.3 | Run diagnostics | Select run, click "Analyze" | Spinning icon, "Analyzing..." label, disabled |
| 4.4.4 | Diagnostics results | After analysis | Convergence card ("Converging" with green TrendingDown) + Overfit Risk card ("Low Risk" with blue badge) |
| 4.4.5 | Diagnostic issues | After analysis | Issue cards with severity, type, description, recommendation (in foundry-cast green) |
| 4.4.6 | Model versions empty | No versions | "No model versions registered" message |
| 4.4.7 | Merge adapters | Check merge section | Method selector (Linear/TIES), adapter checkboxes, output name input, "Run Merge" button |
| 4.4.8 | Method toggle | Click Linear then TIES | Active method highlights in foundry-cast |
| 4.4.9 | Adapter selection | Check checkboxes next to adapters | Selected adapters highlight |
| 4.4.10 | Merge disabled | Less than 2 adapters or no output name | "Run Merge" button disabled (50% opacity) |
| 4.4.11 | Run merge | Select 2+ adapters, enter name, click "Run Merge" | Button changes to "Merging...", after 2s result appears in Merge History |
| 4.4.12 | Merge history | After merge | Shows output path, method, adapter count, date |

---

## 5. Hearth (Chat Interface)

### 5.1 Layout
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 5.1.1 | Three columns | Navigate to /hearth | Conversation list (left, 240px), Chat area (center), Citation panel (right, toggleable) |
| 5.1.2 | Panel toggle - conversations | Click PanelLeftClose button in header | Conversation list hides; click PanelLeft to show again |
| 5.1.3 | Panel toggle - citations | Click PanelRightClose button in header | Citation panel hides; click PanelRight to show again |
| 5.1.4 | Header content | Check header | Flame icon + "Hearth" title, panel toggle buttons, model selector dropdown |

### 5.2 Conversation List
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 5.2.1 | New Chat button | Click "New Chat" | Creates new conversation, adds to list, selects it |
| 5.2.2 | Empty state | No conversations | MessageSquare icon + "No conversations yet" |
| 5.2.3 | Conversation item | Create conversation | Shows title, relative time (e.g. "now"), message count |
| 5.2.4 | Active highlight | Select a conversation | Highlighted with hearth-glow border/tint |
| 5.2.5 | Delete button | Hover over conversation | Trash icon appears on hover, click to delete |
| 5.2.6 | Delete active | Delete the selected conversation | Removed from list, chat area resets |
| 5.2.7 | Search | Type in search box | Filters conversations by title |
| 5.2.8 | Search no results | Type nonexistent text | "No matching conversations" |
| 5.2.9 | Relative time | Check timestamps | Shows "now", "5m", "2h", "3d", or "Feb 25" format |

### 5.3 Chat Area
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 5.3.1 | Empty state | No messages in conversation | "Start a conversation" prompt with Flame icon |
| 5.3.2 | Chat input | Check bottom of chat area | Textarea with "Ask a question about your documents..." placeholder |
| 5.3.3 | Type message | Type in textarea | Text appears, character count shows next to send button |
| 5.3.4 | Textarea auto-resize | Type multiple lines | Textarea grows up to 6 lines max |
| 5.3.5 | Send via Enter | Type text, press Enter | Message sent, input cleared, user message appears right-aligned |
| 5.3.6 | Shift+Enter | Press Shift+Enter | New line added (not sent) |
| 5.3.7 | Send via button | Click send button | Same as Enter |
| 5.3.8 | Send button states | Empty input vs. text present | Disabled (gray) when empty, active (hearth-glow amber) when text present |
| 5.3.9 | User message bubble | Send a message | Right-aligned, ember/orange tint background, user text visible |
| 5.3.10 | Assistant response | After sending | Typing indicator (ember breathing bar + "thinking") for ~1.5s, then assistant message appears |
| 5.3.11 | Assistant bubble | Check response | Left-aligned, dark background, contains placeholder text with [1] and [2] citation badges |
| 5.3.12 | Citation badges | Check [1] and [2] in response | Styled as small amber square badges, hoverable with title tooltip showing doc title + page |
| 5.3.13 | Click citation | Click [1] badge in response | Citation panel opens (if closed), citation #1 highlighted |
| 5.3.14 | Timestamps | Check message bubbles | Clock icon + HH:MM timestamp on each message |
| 5.3.15 | Feedback buttons | Hover over assistant message | ThumbsUp and ThumbsDown buttons appear |
| 5.3.16 | Disabled during streaming | While assistant is "thinking" | Input disabled, "Generating response..." text, send button grayed |
| 5.3.17 | Auto-scroll | Send multiple messages | Chat scrolls to bottom on new messages |
| 5.3.18 | Hint text | Check below input | "Enter to send · Shift+Enter for new line" |

### 5.4 Citation Panel
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 5.4.1 | Header | Check panel header | "Sources" title with FileText icon, citation count badge, close button |
| 5.4.2 | Empty state | No citations | "Citations will appear here when the assistant references documents." |
| 5.4.3 | Citation cards | After assistant response | 2 citation cards: numbered, document title, section, page number, relevance badge |
| 5.4.4 | Relevance badges | Check badges | High (>=0.8)=green, Medium (0.5-0.79)=yellow, Low (<0.5)=gray |
| 5.4.5 | Expand citation | Click a citation card | Reveals full snippet text and relevance percentage |
| 5.4.6 | Collapse citation | Click expanded card | Collapses back to summary |
| 5.4.7 | Active citation | Click [1] in chat | Citation #1 card highlights with hearth-glow tint |
| 5.4.8 | Close panel | Click close (PanelRightClose) button | Panel hides |

### 5.5 Model Switcher
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 5.5.1 | Trigger button | Check header | Shows active model name with status dot, or "No model" |
| 5.5.2 | Open dropdown | Click model switcher | Dropdown appears with "Model Slots" header, list of models |
| 5.5.3 | Model item | Check model in dropdown | Shows status icon, model name, base model name |
| 5.5.4 | Status indicators | Check dot/icon colors | Ready=green (glowing), Loading=yellow (pulsing), Error=red, Unloaded=gray |
| 5.5.5 | Select model | Click a model | Model selected, dropdown closes, trigger updates |
| 5.5.6 | Load/Unload | Check action buttons | Unloaded models show Power icon (load), ready models show PowerOff (unload) |
| 5.5.7 | Close on outside click | Click outside dropdown | Dropdown closes |
| 5.5.8 | Chevron rotation | Open/close dropdown | Chevron rotates 180 degrees when open |
| 5.5.9 | Empty state | No models registered | "No models registered" message |

---

## 6. Settings

### 6.1 Layout
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 6.1.1 | Navigation | Navigate to /settings | Left nav (192px) + scrollable content area |
| 6.1.2 | Section nav | Check left panel | 6 sections: General, Quarry, Forge, Foundry, Hearth, About |
| 6.1.3 | Nav icons | Check each nav item | Icons match tool identity with correct colors when active |
| 6.1.4 | Active section | Click a nav item | Smooth-scrolls to section, nav item highlights |
| 6.1.5 | Scroll tracking | Manually scroll content | Nav highlights update to match visible section |

### 6.2 General Settings
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 6.2.1 | Backend URL | Check General section | Text input with Server icon, pre-filled "http://127.0.0.1:8420" |
| 6.2.2 | Edit URL | Change URL value | "Unsaved changes" warning appears in nav, Reset/Save buttons in header |
| 6.2.3 | Theme selector | Check theme options | Dark (selected), Light (disabled with "coming soon") |
| 6.2.4 | Light theme disabled | Click Light | Nothing happens (disabled, cursor-not-allowed) |

### 6.3 Tool Settings
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 6.3.1 | Quarry strategy | Open Quarry section | Dropdown: Hierarchy, Recursive, Fixed Size |
| 6.3.2 | Quarry max file size | Check input | Number input, pre-filled 100, "MB" label |
| 6.3.3 | Forge target examples | Check Forge section | Number input, pre-filled 50 |
| 6.3.4 | Forge auto-save | Check toggle | Toggle switch in amber, currently ON |
| 6.3.5 | Toggle switch | Click auto-save toggle | Switches off (ToggleLeft icon, gray), changes tracked |
| 6.3.6 | Foundry base model | Check Foundry section | Dropdown: Llama 3.1 8B, Mistral 7B, Phi-3 Mini |
| 6.3.7 | Foundry LoRA rank | Check input | Number input, pre-filled 16, min 4, step 4 |
| 6.3.8 | Hearth model slot | Check Hearth section | Dropdown: Slot 0 (Primary), Slot 1, Slot 2 |
| 6.3.9 | Hearth streaming | Check toggle | Toggle switch in hearth-glow color, currently ON |

### 6.4 Save/Reset
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 6.4.1 | Unsaved indicator | Change any setting | Yellow "Unsaved changes" warning in left nav |
| 6.4.2 | Save button | Click "Save" | "Saving..." text briefly, then "Unsaved changes" disappears |
| 6.4.3 | Reset button | Change settings, click "Reset" | All settings revert to defaults |
| 6.4.4 | Buttons disabled during save | Click Save | Reset and Save buttons disabled during save animation |

### 6.5 About Section
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 6.5.1 | App info | Scroll to About | "Kiln" name, "Version 0.2.0 (MVP)", description text |
| 6.5.2 | Tool status grid | Check 2x2 grid | 4 tools with icons, "Complete" status (green), test counts |
| 6.5.3 | Documentation links | Check links grid | Architecture, API Reference, Installation, Troubleshooting (with ExternalLink icon) |

---

## 7. Common Components

### 7.1 Error Handling
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 7.1.1 | Error boundary | Trigger a component error | ErrorBoundary catches it, renders fallback UI |
| 7.1.2 | Error toast | Trigger an API error | Error toast appears at top of screen |

### 7.2 Toast Notifications
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 7.2.1 | Toast container | Check bottom-right of screen | ToastContainer renders (empty when no toasts) |
| 7.2.2 | Success toast | Trigger a success action | Green toast appears, auto-dismisses |
| 7.2.3 | Error toast | Trigger an error | Red toast appears |
| 7.2.4 | Toast dismiss | Click X on toast | Toast removed immediately |
| 7.2.5 | Multiple toasts | Trigger several actions | Toasts stack vertically |

### 7.3 Loading States
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 7.3.1 | Skeleton | When data is loading | Pulsing skeleton rectangles visible |
| 7.3.2 | Empty state | Component with no data | EmptyState with icon, title, description, optional action button |

---

## 8. Design System & Visual Polish

### 8.1 Typography
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 8.1.1 | Display font | Check headings | DM Sans font |
| 8.1.2 | Body font | Check body text | IBM Plex Sans font |
| 8.1.3 | Mono font | Check code/numbers | IBM Plex Mono font |

### 8.2 Colors & Theme
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 8.2.1 | Background | Check body | #0C0E12 (kiln-900) |
| 8.2.2 | Panel backgrounds | Check sidebars/panels | #161921 (kiln-800) |
| 8.2.3 | Primary accent | Check buttons/active states | #E8734A (ember) |
| 8.2.4 | Tool identity colors | Navigate to each tool | Quarry=#7C92A8, Forge=#D4915C, Foundry=#6BA089, Hearth=#D4A058 |
| 8.2.5 | No legacy tokens | Inspect all components | No `chonk-*`, `surface-*`, `accent-*`, or `pixel-*` classes |

### 8.3 Interactions
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 8.3.1 | Button hover | Hover buttons | Color transitions smoothly (150ms) |
| 8.3.2 | Card hover | Hover interactive cards | Background lightens |
| 8.3.3 | Focus rings | Tab through all focusable elements | Visible ember/orange focus ring |
| 8.3.4 | Animations | Trigger slide-down, fade-in | Smooth 200ms animations |
| 8.3.5 | Scrollbars | Check scrollable areas | Custom dark scrollbar (kiln-600 thumb, transparent track) |

### 8.4 Responsive Behavior
| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 8.4.1 | Minimum width | Resize window narrow | Content doesn't overflow, truncation works (ellipsis on long text) |
| 8.4.2 | Text selection | Select text anywhere | Selection color is ember/orange (30% opacity) |

---

## 9. Cross-Tool Integration

| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 9.1 | Navigate Quarry -> Forge | Click Quarry, then Forge | Each tool maintains its own state (Quarry project stays, Forge disciplines stay) |
| 9.2 | State persistence | Create data in Forge, switch to Foundry, return to Forge | All Forge data preserved (disciplines, competencies, answers) |
| 9.3 | Independent stores | Modify Foundry state | Forge state unaffected |
| 9.4 | Rapid navigation | Quickly click through all 4 tools | No crashes, no flash of wrong content |
| 9.5 | Keyboard rapid switch | Hold Ctrl, press 1-2-3-4 quickly | Each tool renders correctly |

---

## 10. Accessibility

| # | Test | Steps | Expected Result |
|---|------|-------|-----------------|
| 10.1 | Skip link | Tab on page load | "Skip to content" link visible, focuses main area |
| 10.2 | ARIA labels | Check nav rail | `aria-label="Tool navigation"` on nav, `aria-label="Quarry tool"` etc. on each item |
| 10.3 | Main landmark | Check main content | `role="main"` and `id="main-content"` |
| 10.4 | Keyboard navigation | Tab through entire UI | All interactive elements reachable via keyboard |
| 10.5 | Focus visibility | Tab through elements | Clear, visible focus indicators on all focusable items |
| 10.6 | Color contrast | Check text on backgrounds | Text readable against dark backgrounds (4.5:1 minimum for body text) |

---

## Test Summary

| Area | Test Cases |
|------|-----------|
| App Shell & Navigation | 16 |
| Quarry | 9 |
| Forge | 43 |
| Foundry | 25 |
| Hearth | 31 |
| Settings | 17 |
| Common Components | 7 |
| Design System | 13 |
| Cross-Tool Integration | 5 |
| Accessibility | 6 |
| **Total** | **172** |
