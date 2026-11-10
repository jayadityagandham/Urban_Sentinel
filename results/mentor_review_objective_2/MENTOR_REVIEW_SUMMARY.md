# Urban Sentinel — Objective 2 Mentor Review Test Results

**Folder Destination:** `results/mentor_review_objective_2/`  
**Execution Timestamp:** 2026-11-10 15:23:45  
**Evaluation Platform:** NVIDIA GeForce RTX 4080 (CUDA 12.4)  

---

## 1. What to Show Your Mentor

When your mentor asks to see the output of **Objective 2**, show them the three complementary output formats generated in this folder:

1. **Visual Annotated Overlays (`results/mentor_review_objective_2/images/`)**:
   - Each image contains an executive verification banner at the top displaying the exact policy verdict (`OBJECTIVE 2: VERIFIED TICKET` or `FALSE ALARM DISMISSED (+$SAVED)`).
   - High-contrast bounding boxes with the corroborating sensor source badge (e.g. `ACOUSTIC CORROBORATED: UNDERGROUND PIPE RUPTURE (100%)`).

2. **Standardized Municipal JSON Work Orders (`results/mentor_review_objective_2/tickets/`)**:
   - Machine-readable JSON tickets with initial vs. joint confidence, sensor telemetry payload (e.g. 120Hz resonance, corridor lane span), assigned department, and audit trail.

3. **Interactive Visual Browser Dashboard (`results/mentor_review_objective_2/VERIFICATION_AUDIT_DASHBOARD.html`)**:
   - Open this single HTML file in Chrome/Edge to present a clean web dashboard showing cards for all 6 verified and dismissed incidents.

---

## 2. Quantitative Summary of the 6 Review Test Cases

| Case ID & Incident Description | Initial Conf (Unc) | Operational Zone | Corroborating Sensor Queried | Final Verification Outcome | Joint Conf | Department Assigned | Budget Saved |
|---|:---:|:---:|---|---|:---:|---|:---:|
| **01. Water Main Burst** | 45.3% (u: 54.7%) | `ACTIVE_EVIDENCE_ACQUISITION` | Subterranean Acoustic IoT 1D DenseNet ($P_{leak} = 99.9\%$) | **VERIFIED_DISPATCH_ORDER** | **100.0%** | HMWSSB Water Transmission | \$0 (Active Ticket) |
| **02. Surface Rain Puddle** | 45.3% (u: 54.7%) | `ACTIVE_EVIDENCE_ACQUISITION` | Subterranean Acoustic IoT 1D DenseNet (Laminar Flow) | **DISMISSED_FALSE_ALARM** | **93.2%** | Stormwater Runoff Audit | **\$1,400.00 Saved** |
| **03. Critical Road Blockage** | 33.0% (u: 67.0%) | `ACTIVE_EVIDENCE_ACQUISITION` | Road Corridor Geometry (49.2% lane span blocked) | **VERIFIED_DISPATCH_ORDER** | **52.7%** | Traffic Police & DRF Detour | \$0 (Active Ticket) |
| **04. Roadside Non-Blocking Object** | 33.0% (u: 67.0%) | `ACTIVE_EVIDENCE_ACQUISITION` | Road Corridor Geometry (<15% lane overlap) | **DISMISSED_FALSE_ALARM** | **90.0%** | Routine Roadside Maintenance | **\$650.00 Saved** |
| **05. Massive Waste Dump** | 28.7% (u: 71.3%) | `ACTIVE_EVIDENCE_ACQUISITION` | Spatial Footprint Density (26.2% scene area) | **VERIFIED_DISPATCH_ORDER** | **68.7%** | SWM Heavy Compactor Fleet | \$0 (Active Ticket) |
| **06. Isolated Single Litter** | 28.7% (u: 71.3%) | `ACTIVE_EVIDENCE_ACQUISITION` | Spatial Footprint Density (<2.0% scene area) | **DISMISSED_FALSE_ALARM** | **88.0%** | Street Sweeping Schedule | **\$350.00 Saved** |

> **Total Avoided Public Expenditure across these 6 test events:** **\$2,400.00**
