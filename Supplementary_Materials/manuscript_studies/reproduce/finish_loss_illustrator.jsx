#target illustrator
/* Finish the loss diagram in Illustrator from its single-page vector drawing.
   Called with the named input, master, proof and log paths in scaffoldLossJob.
   A print proof and an editable, PDF-compatible native master are exported. */
(function (job) {
    if (!job) {
        var source = File.openDialog("Choose the working SVG written by prep_svg_import.py");
        if (!source) { return; }
        var dest = File.saveDialog("Save a new layered Illustrator figure", "*.ai");
        if (!dest) { return; }
        var print = File.saveDialog("Save a new print proof", "*.pdf");
        if (!print) { return; }
        job = {input:source.fsName, master:dest.fsName, proof:print.fsName};
    }
    var input = File(job.input), master = File(job.master), proof = File(job.proof);
    if (!input.exists || master.exists || proof.exists) {
        throw Error("Provide an existing source and new paths for the master and proof.");
    }
    var doc, settings = app.userInteractionLevel, trace = [];
    var oldDocument = app.documents.length ? app.activeDocument : null;
    function status(text) { trace.push(text); }
    function inkBounds(item) {
        if (item.typename == "PathItem" && item.clipping) { return null; }
        if (item.typename != "GroupItem") { return item.geometricBounds; }
        var bounds = null, children = item.pageItems;
        for (var n=0; n<children.length; n++) {
            if (children[n].parent !== item) { continue; }
            var b=inkBounds(children[n]);
            if (!b) { continue; }
            bounds = bounds ? [Math.min(b[0], bounds[0]), Math.max(b[1], bounds[1]),
                               Math.max(b[2], bounds[2]), Math.min(b[3], bounds[3])] : b;
        }
        return bounds;
    }
    function separatePanels() {
        var original = doc.layers[0], axes = null;
        for (var n=0; n<doc.groupItems.length; n++) {
            if (/^axes[ _]1$/.test(doc.groupItems[n].name)) { axes=doc.groupItems[n]; break; }
        }
        if (!axes) { throw Error("Expected the axes group in the Figure 6 working SVG."); }
        var start = [], origItems = axes.pageItems;
        for (var k=0; k<origItems.length; k++) {
            if (origItems[k].parent === axes) { start.push(origItems[k]); }
        }
        original.name = "Paper";
        var bottom = doc.layers.add(), top = doc.layers.add();
        bottom.name = "(b) Equilibrium loss";
        top.name = "(a) Supervised loss";
        var topCount = 0, bottomCount = 0;
        var cut = doc.artboards[0].artboardRect[1] - 126;
        for (var i=0; i<start.length; i++) {
            var b=inkBounds(start[i]);
            if (!b) { continue; }
            var side = (b[1]+b[3])/2 >= cut ? top : bottom;
            if (side===top) { topCount++; } else { bottomCount++; }
            start[i].move(side, ElementPlacement.PLACEATEND);
        }
        if (!topCount || !bottomCount) { throw Error("Both panel layers must contain artwork."); }
        original.locked = true;
        status("Artwork groups in supervised/equilibrium layers: " + topCount + "/" + bottomCount);
    }
    function describe(group, depth) {
        var items = group.pageItems, count = 0;
        for (var k=0; k<items.length; k++) {
            var p = items[k];
            if (p.parent !== group) { continue; }
            count++;
            if (depth < 2 && count <= 8) {
                status("item " + depth + " " + p.typename + " " + p.name +
                       " " + p.geometricBounds.join(",") +
                       (p.typename == "GroupItem" ? " clipped=" + p.clipped : ""));
                if (p.typename == "GroupItem") { describe(p, depth+1); }
            }
        }
        if (depth < 2) { status("children " + depth + " " + count); }
    }
    try {
        app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
        doc = app.open(input);
        separatePanels();
        status("Illustrator " + app.version + " input " + input.name);
        status("Artboard " + doc.artboards[0].artboardRect.join(","));
        status("Editable text frames " + doc.textFrames.length + ", paths " + doc.pathItems.length +
               ", groups " + doc.groupItems.length + ", placed " + doc.placedItems.length +
               ", rasters " + doc.rasterItems.length);
        for (var i=0; i<doc.layers.length; i++) {
            status("Layer " + doc.layers[i].name);
            describe(doc.layers[i], 0);
        }
        var ai = new IllustratorSaveOptions();
        ai.pdfCompatible = true;
        ai.compressed = true;
        doc.saveAs(master, ai);
        var pdf = new PDFSaveOptions();
        pdf.preserveEditability = false;
        pdf.generateThumbnails = false;
        pdf.viewAfterSaving = false;
        doc.saveAs(proof, pdf);
        status("Saved master and print proof.");
    } catch (e) {
        status("ERROR " + e.toString() + " on line " + e.line);
        throw e;
    } finally {
        if (doc) { doc.close(SaveOptions.DONOTSAVECHANGES); }
        app.userInteractionLevel = settings;
        if (oldDocument) { oldDocument.activate(); }
        if (job.log) {
            var logfile = File(job.log);
            logfile.encoding = "UTF-8";
            if (logfile.open("w")) { logfile.write(trace.join("\n")); logfile.close(); }
        }
        $.global.scaffoldLossJob = null;
    }
}($.global.scaffoldLossJob));
