#target illustrator
/* Draw the ledger-relation panel directly in Illustrator. Choose File > Scripts >
   Other Script, then save the PDF-compatible .ai beside fig05_architectures_1.ai.
   clean_message_groups.py uses the native panel at its original print size. */
(function (job) {
    var target;
    if (job) {
        target = File(job.master);
    } else {
        target = File.saveDialog("Save the ledger relations Illustrator master", "*.ai");
        if (!target) { return; }
    }
    if (target.exists) { throw Error("Choose a new path for the master."); }

    var doc, previous = app.documents.length ? app.activeDocument : null;
    var interaction = app.userInteractionLevel;
    try {
        app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;
        doc = app.documents.add(DocumentColorSpace.RGB, 466, 87);
        var board = doc.artboards[0].artboardRect;
        doc.artboards[0].name = "Ledger and beam update";
        function point(x, y) { return [board[0] + x, board[1] - y]; }
        function rgb(r, g, b) {
            var c = new RGBColor(); c.red=r; c.green=g; c.blue=b; return c;
        }
        var ink = rgb(34,39,39), member = rgb(115,89,144);
        var span = rgb(55,131,77), beam = rgb(205,116,29);
        var lashing = rgb(155,60,59), white = rgb(255,255,255);
        var pale = rgb(243,231,211);
        var regular = app.textFonts.getByName("TimesNewRomanPSMT");
        var bold = app.textFonts.getByName("TimesNewRomanPS-BoldMT");
        var italic = app.textFonts.getByName("TimesNewRomanPS-ItalicMT");

        // All coordinates are in typographic points, measured from the artboard top left.
        function line(group, coords, color, width, dash) {
            var p=group.pathItems.add(), pts=[];
            for (var k=0; k<coords.length; k+=2) { pts.push(point(coords[k],coords[k+1])); }
            p.setEntirePath(pts); p.filled=false; p.stroked=true;
            p.strokeColor=color; p.strokeWidth=width;
            if (dash) { p.strokeDashes=dash; }
            return p;
        }
        function circle(group, x, y, radius, fill, edge, weight) {
            var p=group.pathItems.ellipse(board[1]-y+radius,board[0]+x-radius,2*radius,2*radius);
            p.filled=true; p.fillColor=fill; p.stroked=!!edge;
            if (edge) { p.strokeColor=edge; p.strokeWidth=weight; }
            return p;
        }
        function label(group, x, y, value, size, font, align) {
            var f=group.textFrames.pointText(point(x,y)); f.contents=value;
            var a=f.textRange.characterAttributes;
            a.textFont=font||regular; a.size=size; a.fillColor=ink;
            f.textRange.paragraphAttributes.justification = align || Justification.LEFT;
            return f;
        }
        function indexedBeam(frame) {
            var letters=frame.characters;
            letters[letters.length-2].characterAttributes.textFont=italic;
            var digit=letters[letters.length-1].characterAttributes;
            digit.size=6.4; digit.baselineShift=-1.6;
        }
        function arrow(group,x1,y1,x2,y2) {
            var dx=x2-x1, dy=y2-y1, length=Math.sqrt(dx*dx+dy*dy);
            var ux=dx/length, uy=dy/length, h=4.6, x=x2-h*ux, y=y2-h*uy;
            line(group,[x1,y1,x,y],ink,.72);
            var p=group.pathItems.add();
            p.setEntirePath([point(x2,y2),point(x-1.65*uy,y+1.65*ux),point(x+1.65*uy,y-1.65*ux)]);
            p.closed=true; p.stroked=false; p.filled=true; p.fillColor=ink;
        }
        function dimension(group,left,right,y,name,gap,colour,dashes) {
            var mid=(left+right)/2;
            line(group,[left,y,mid-gap,y],colour,.65,dashes);
            line(group,[mid+gap,y,right,y],colour,.65,dashes);
            line(group,[left,y,left,y+3.4],colour,.7);
            line(group,[right,y,right,y+3.4],colour,.7);
            label(group,mid,y+2.35,name,8.15,regular,Justification.CENTER);
        }
        function joint(group,x,y,focus) {
            if (focus) { circle(group,x,y,3.9,white,beam,.8); }
            circle(group,x,y,2.1,ink,null,0);
        }
        function state(group,x,y) {
            // Six editable cells repeat the relation-state symbol in the author's hierarchy strip.
            var w=2.4, h=3.75, gap=.65;
            for (var i=0;i<6;i++) {
                var p=group.pathItems.rectangle(board[1]-y+h/2,board[0]+x-8.8+i*(w+gap),w,h);
                p.stroked=true; p.strokeWidth=.4; p.strokeColor=beam; p.filled=true; p.fillColor=pale;
            }
        }
        function endpoints(group, centre, gathering) {
            var left=centre-35, right=centre+35, baseline=64, stateY=40;
            line(group,[left,baseline,right,baseline],beam,1.35);
            if (gathering) {
                arrow(group,left+2.6,baseline-2.5,centre-9.6,stateY+2.5);
                arrow(group,right-3.7,baseline-3.0,centre+9.6,stateY+2.5);
            } else {
                arrow(group,centre-9.6,stateY+2.5,left+2.7,baseline-2.4);
                arrow(group,centre+9.6,stateY+2.5,right-3.8,baseline-3.0);
            }
            state(group,centre,stateY);
            joint(group,left,baseline,false); joint(group,right,baseline,true);
            label(group,left,77,"Joint 1",8.5,regular,Justification.CENTER);
            label(group,right,77,"Joint 2",8.5,regular,Justification.CENTER);
            indexedBeam(label(group,centre+12,stateY+2.3,"e1",8.7,italic));
        }

        var ledger=doc.layers[0]; ledger.name="Ledger and physical relations";
        var bay=doc.layers.add(); bay.name="Span and whole-member extents";
        var gather=doc.layers.add(); gather.name="Gather to beam";
        var scatter=doc.layers.add(); scatter.name="Scatter to endpoints";
        var title=doc.layers.add(); title.name="Headings";
        label(title,2,10,"(a)  Four relation families on a ledger",10.7,bold);
        var update=label(title,228,10,"One update of beam e1",10.7,bold);
        indexedBeam(update);

        var xs=[13,60,107,154,201], baseline=48;
        dimension(bay,xs[0],xs[4],20,"Whole member",27,member,[2.5,1.5]);
        dimension(bay,xs[0],xs[2]-.9,31,"Bay span",17,span);
        dimension(bay,xs[2]+.9,xs[4],31,"Bay span",17,span);
        line(ledger,[xs[0],baseline,xs[4],baseline],beam,1.0);
        line(ledger,[xs[1],baseline,xs[2],baseline],beam,2.1);
        indexedBeam(label(ledger,83.5,44.0,"Beam e1",8.35,regular,Justification.CENTER));
        // The two red links meet different poles at the same ledger joint.
        line(ledger,[107,48,83,68],lashing,1.05);
        line(ledger,[107,48,131,68],lashing,1.05);
        joint(ledger,83,68,false); joint(ledger,131,68,false);
        label(ledger,83,79.2,"Standard lashing",8.4,regular,Justification.CENTER);
        label(ledger,145,79.2,"Transom lashing",8.4,regular,Justification.CENTER);
        for (var n=0;n<xs.length;n++) {
            joint(ledger,xs[n],baseline,n===2);
            label(ledger,xs[n],60,String(n),8.1,regular,Justification.CENTER);
        }
        label(gather,281,25,"Gather",9.4,bold,Justification.CENTER);
        label(scatter,405,25,"Scatter",9.4,bold,Justification.CENTER);
        endpoints(gather,281,true);
        endpoints(scatter,405,false);

        var ai=new IllustratorSaveOptions(); ai.pdfCompatible=true; ai.compressed=true;
        doc.saveAs(target,ai);
        if (job && job.log) {
            var f=File(job.log); f.encoding="UTF-8";
            if(f.open("w")) {
                f.write("Adobe Illustrator "+app.version+"\nNative layers "+doc.layers.length+
                        ", paths "+doc.pathItems.length+", live labels "+doc.textFrames.length+
                        ", rasters "+doc.rasterItems.length+"\n"); f.close();
            }
        }
    } finally {
        if (doc) { doc.close(SaveOptions.DONOTSAVECHANGES); }
        app.userInteractionLevel=interaction;
        if (previous) { previous.activate(); }
        $.global.ledgerPanelJob=null;
    }
}($.global.ledgerPanelJob));
