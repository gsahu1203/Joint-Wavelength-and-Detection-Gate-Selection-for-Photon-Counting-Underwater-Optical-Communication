"""Prepare author completion notes, highlights and a cover-letter draft."""
from docx import Document

from formatting import TITLE, style_doc
from optics import ROOT


def write_notes():
    doc = Document()
    style_doc(doc)
    doc.core_properties.title = "Submission notes and draft cover letter"
    doc.core_properties.comments = ""
    doc.add_paragraph("Submission notes and draft cover letter", style="Title")
    doc.add_paragraph(TITLE)
    doc.add_heading("Proposed journal", 1)
    for text in [
        "Optics Communications (ISSN 0030-4018), original theoretical and numerical research. The publisher’s scope includes classical and quantum optics and optical information processing. The GSI catalogue lists Science Citation Index Expanded coverage.",
        "Publisher scope  https://shop.elsevier.com/journals/optics-communications/0030-4018",
        "Indexing catalogue  https://repository.gsi.de/record/33704",
        "The journal-specific Guide for Authors could not be loaded. Confirm the current article type and upload requirements in the submission portal.",
    ]:
        doc.add_paragraph(text)
    doc.add_heading("Items for author confirmation", 1)
    for text in [
        "Names, author order, affiliations and corresponding author information",
        "Funding, competing interests and author contributions",
        "Final data and code availability statement, with a repository DOI if deposited",
        "Review of all references, data and conclusions, followed by approval of the final AI-use disclosure and manuscript by all authors",
    ]:
        doc.add_paragraph(text, style="List Bullet")
    doc.add_heading("Draft highlights", 1)
    highlights = [
        "Joint selection compares 63 wavelength–gate pairs at equal pulse energy.",
        "Pilot inversion corrects first-photon censoring and dark occupancy.",
        "Finite-history count mixtures account for delayed symbols.",
        "Joint physics reduces simulated bright-ambient BER from 9.48% to 7.00%.",
        "Matched classical controls show no consistent hybrid gain.",
    ]
    for text in highlights:
        assert len(text) <= 85
        doc.add_paragraph(text, style="List Bullet")
    doc.add_page_break()
    doc.add_heading("Draft cover letter", 1)
    for text in [
        "[Date]",
        "Dear Editor,",
        f"Please consider our original research manuscript “{TITLE}” for Optics Communications.",
        "We investigate how the wavelength and the physical detector gate interact in blue–green underwater links. A gate can admit useful photons, ambient light and delayed photons from previous symbols. We derive a regime-dependent criterion for gate widening, invert censored first-arrival pilots and use the fitted photon-count distributions to select a wavelength, gate start and width under a common emitted pulse energy.",
        "In six independent simulation regimes, the joint physics-based policy reduces uncoded bit error relative to wavelength selection by received energy followed by gate optimisation. Under bright ambient light the mean error falls from 9.48% to 7.00%, with a paired reduction of 2.48 percentage points. A three-qubit score correction and matched classical networks share the fitted detector rule. Their comparison identifies the physical calibration and joint optical decision as the main sources of improvement.",
        "The manuscript distinguishes simulations from the proposed optical validation. The accompanying package provides the simulation inputs, source code, fixed splits, trained models, numerical checks and reproducible figures.",
        "[Insert the journal’s exclusivity, original-publication and author-approval statements after confirming them with all authors.]",
        "Sincerely,",
        "[Corresponding author name, affiliation and email]",
    ]:
        doc.add_paragraph(text)
    doc.save(ROOT / "output/Submission_Notes_and_Cover_Letter.docx")


if __name__ == "__main__":
    write_notes()
