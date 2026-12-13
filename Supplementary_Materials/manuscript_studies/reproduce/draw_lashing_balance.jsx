#target illustrator
/* Adobe Illustrator. File > Scripts > Other Script. Keep the two worked-case
   records beside this file or in the manuscript's data directory. */
(function () {
    var folder = new File($.fileName).parent;
    var job = $.global.lashingFigureJob;
    var data = job ? new Folder(job.data) : folder;
    if (!new File(data + "/worked_case_audit.json").exists) {
        data = new Folder(folder.parent + "/data");
    }
    function read(name) {
        var f = new File(data + "/" + name);
        f.encoding = "UTF-8";
        if (!f.open("r")) {throw new Error("Missing record " + f.fsName);}
        var s = f.read(); f.close(); return s;
    }
    // The supplied file is JSON produced by the numerical FEM audit.
    var audit = eval("(" + read("worked_case_audit.json") + ")");
    var rows = read("worked_joint_actions.csv").replace(/\r/g, "").split("\n");
    var actions = {J77:{}, J497:{}, J1069:{}};
    for (var i = 1; i < rows.length; i++) {
        if (!rows[i]) { continue; }
        var c = rows[i].split(",");
        actions[c[0]][c[1]] = [1000 * Number(c[3]),1000 * Number(c[5]),1000 * Number(c[7])];
    }
    var st = audit.joint_details.J77, ld = audit.joint_details.J497;
    var horizontalSlip = 1000*(ld.translation_m[0] - st.translation_m[0]);
    var slip = ld.translation_m[2] - st.translation_m[2];
    var turn = ld.rotation_rad[1] - st.rotation_rad[1];
    var spring = audit.selected_spring;
    var horizontalForce = -spring.KUx_kN_per_m * horizontalSlip;
    var force = -1000 * spring.KUz_kN_per_m * slip, moment = -1000 * spring.KRy_kNm_per_rad * turn;
    function check(a,b) { if (Math.abs(a-b)>1e-4) {throw new Error("FEM balance check failed: " + a + ", " + b);} }
    check(horizontalForce,actions.J497.Lashing[0]); check(force,actions.J497.Lashing[1]); check(moment,actions.J497.Lashing[2]);
    for (var n = 0; n < 3; n++) {check(actions.J77.Lashing[n],-actions.J497.Lashing[n]);}

    if (audit.point_loads.length!==1 || audit.point_loads[0].joint!=="J1069" || audit.point_loads[0].kN!==1) {
        throw new Error("This drawing represents the 1 kN transom-end load at J1069.");
    }
    check(actions.J497.Applied[1],-1000*ld.nodal_self_weight_kN);
    for (var n=0; n<3; n++) {check(actions.J1069.L371[n],-actions.J497.Transom[n]);}

    // Refresh the numbered master when available. This keeps the publication
    // fonts, line styles, artboard and editable dimensions in the figure.
    var template = job && job.template ? new File(job.template) :
        new File(folder.parent + "/figures/Figure_8_worked_lashing_balance.ai");
    if (!template.exists) {template = new File(folder+"/illustrator/Figure_8_worked_lashing_balance.ai");}
    if (template.exists) {
        var target=job ? new Folder(job.output) : new Folder(folder+"/regenerated");
        if (!target.exists) target.create();
        var destination=new File(target+"/Figure_8_worked_lashing_balance.ai");
        if (destination.fsName===template.fsName) throw new Error("Choose a separate output folder.");
        for(var z=0;z<app.documents.length;z++){
            var docPath="";
            try{docPath=app.documents[z].fullName.fsName;}catch(openError){}
            if(docPath===template.fsName || docPath===destination.fsName)throw new Error("Close the input and output drawings before running this script.");
        }
        var keepSystem=app.coordinateSystem, drawing=null, saved=false;
        try {
            app.coordinateSystem=CoordinateSystem.DOCUMENTCOORDINATESYSTEM;
            drawing=app.open(template);
            var ar=drawing.artboards[0].artboardRect;
            var labels=drawing.textFrames;
            if(labels.length!==96 || Math.abs(ar[2]-ar[0]-558)>.1)throw new Error("A different artboard is open.");
            function findFrame(x,y) {
                var hit=null;
                for(var q=0;q<labels.length;q++){
                    var b=labels[q].geometricBounds;
                    if(Math.abs((b[0]+b[2])/2-ar[0]-x)>4 || Math.abs(ar[1]-(b[1]+b[3])/2-y)>3)continue;
                    if(hit!==null)throw new Error("Ambiguous label near "+x+", "+y);
                    hit=labels[q];
                }
                if(hit===null)throw new Error("Missing label near "+x+", "+y);
                return hit;
            }
            function setLabel(x,y,s,endX) {
                var t=findFrame(x,y);
                if(t.contents!==s) t.contents=s;
                var b=t.geometricBounds;
                var dx=endX+ar[0]-(b[0]+b[2])/2;
                if(Math.abs(dx)>.05)t.translate(dx,0);
            }
            var bodyJoints=["J77","J497"];
            var bodySources=[["Below","Above"],["Left","Right"]];
            for(var row=0;row<2;row++){
                var r=actions[bodyJoints[row]];
                for(var axis=0;axis<3;axis++){
                    var xs=axis===1?[328,381,425,467,505]:(axis===2?[61,116,166,218]:[338,393,443,495]);
                    var digits=axis===1?2:3;
                    var ty=(axis===1?123.5:300.5)+18*row;
                    var values=[r[bodySources[row][0]][axis],r[bodySources[row][1]][axis],r.Lashing[axis],r.Transom[axis],r.Applied[axis]];
                    check(values[0]+values[1]+values[2]+values[3]+values[4]+r.Reaction[axis],0);
                    for(var col=0;col<xs.length;col++){
                        var signText=signed(values[col],digits);
                        var oldLabel=findFrame(xs[col],ty).contents;
                        if(oldLabel.charAt(0)!==signText.charAt(0))throw new Error("A force or moment has reversed. Review its direction before publishing.");
                        var suffix=(col===0?(row?" (l)":" (b)"):(col===1?(row?" (r)":" (a)"):""));
                        setLabel(xs[col],ty,signText+suffix,xs[col]);
                    }
                }
            }
            setLabel(467,104.6,"L371",467);
            setLabel(505,104.6,"Weight",505);
            for(var q=0;q<labels.length;q++) {
                var t=labels[q],b=t.geometricBounds;
                if(t.contents==="Applied load")t.contents="Self-weight";
                if(t.contents.indexOf("Relative vertical movement")===0)t.contents="Relative vertical movement  "+signed(1000*slip,3)+" mm";
                if(t.contents.indexOf(" = ")===0 && t.contents.indexOf(" mm")>0) {
                    var dz=(b[0]-ar[0]<105?st:ld).translation_m[2];
                    t.contents=" = "+signed(1000*dz,3)+" mm";
                }
                if((t.contents==="u"||t.contents==="x,497")&&b[0]-ar[0]>185 && ar[1]-b[1]>75 && ar[1]-b[1]<92)t.translate(-35,4);
            }
            drawing.selection=null;
            var op=new IllustratorSaveOptions();op.compressed=true;op.pdfCompatible=true;op.embedLinkedFiles=false;
            drawing.saveAs(destination,op);
            saved=true;
            return "Saved "+destination.fsName+" with "+labels.length+" editable labels.";
        } finally {
            if(drawing && !saved)drawing.close(SaveOptions.DONOTSAVECHANGES);
            app.coordinateSystem=keepSystem;
        }
    }
    // Standalone construction is available when the master is absent.

    var W = 558, H = 334;
    var doc = app.documents.add(DocumentColorSpace.RGB, W, H);
    doc.rulerUnits = RulerUnits.Points;
    var art = doc.artboards[0].artboardRect, X = art[0], Y = art[1];
    var regular = app.textFonts.getByName("TimesNewRomanPSMT");
    var bold = app.textFonts.getByName("TimesNewRomanPS-BoldMT");
    var ink = [33,34,34], grey = [102,105,105], pale = [163,168,169];
    var timber = [154,99,32], edge = [94,85,68], transfer = [136,22,48];
    var layer = doc.layers[0]; layer.name = "A \u2022 independent culm motions";
    function color(a) {var k = new RGBColor(); k.red=a[0];k.green=a[1];k.blue=a[2];return k;}
    function pt(x,y) {return [X+x,Y-y];}
    function label(x,y,s,size,font,tone,align) {
        var item = layer.textFrames.pointText(pt(x,y));
        item.contents=s;
        var ca=item.textRange.characterAttributes;
        ca.textFont=font||regular;ca.size=size*1.055;ca.fillColor=color(tone||ink);
        if (align==="right") {item.textRange.paragraphAttributes.justification=Justification.RIGHT;}
        if (align==="center") {item.textRange.paragraphAttributes.justification=Justification.CENTER;}
        return item;
    }
    function path(points, stroke, weight, fill, closed, dash) {
        var p = layer.pathItems.add(), mapped=[];
        for (var k=0;k<points.length;k++) {mapped.push(pt(points[k][0],points[k][1]));}
        p.setEntirePath(mapped);p.closed=!!closed;p.filled=!!fill;p.stroked=!!stroke;
        if (fill) {p.fillColor=color(fill);}
        if (stroke) {p.strokeColor=color(stroke);p.strokeWidth=weight; if (dash) {p.strokeDashes=dash;}}
        return p;
    }
    function line(x,y,u,v,t,w,dash) {return path([[x,y],[u,v]],t||ink,w||.65,null,false,dash);}
    function circle(x,y,r,fill,stroke) {
        var p=layer.pathItems.ellipse(Y-y+r,X+x-r,r*2,r*2);p.stroked=!!stroke;
        if(stroke){p.strokeColor=color(stroke);p.strokeWidth=.7;}
        p.filled=!!fill;if(fill){p.fillColor=color(fill);}return p;
    }
    function pole(x0,y0,x1,y1,half) {
        var dx=x1-x0,dy=y1-y0,L=Math.sqrt(dx*dx+dy*dy),nx=-dy/L*half,ny=dx/L*half;
        path([[x0+nx,y0+ny],[x1+nx,y1+ny],[x1-nx,y1-ny],[x0-nx,y0-ny]],edge,.73,timber,true);
        line(x0,y0,x1,y1,edge,.4);
    }
    function signed(v,d) {
        var sign="";
        if(v < 0){sign="\u2212";}
        if(v > 0){sign="+";}
        return sign+Math.abs(v).toFixed(d);
    }
    function header(letter,x,y,name) {
        label(x,y,"("+letter+")",12,bold); label(x+21,y,name,12,bold);
    }
    function jointLabel(x,y,symbol,sub,value,size) {
        var t=label(x,y,symbol+sub+value,size,regular,ink);
        for(var i=symbol.length;i<symbol.length+sub.length;i++){
            t.characters[i].characterAttributes.size=size*1.055*.76;
            t.characters[i].characterAttributes.baselineShift=-size*.22;
        }
    }
    var motion=[58,64,64];
    function motionArrow(pts) {
        var n=pts.length,p=pts[n-2],q=pts[n-1];
        path(pts,motion,.76,null,false);
        var dx=q[0]-p[0],dy=q[1]-p[1],len=Math.sqrt(dx*dx+dy*dy);
        dx/=len;dy/=len;
        var b=[q[0]-dx*3.7,q[1]-dy*3.7];
        path([q,[b[0]-dy*1.35,b[1]+dx*1.35],[b[0]+dy*1.35,b[1]-dx*1.35]],null,0,motion,true);
    }
    function rotationArrow(x,y) {
        // Screen y increases downwards. Looking at X right and Z upwards,
        // positive rotation about global Y sweeps clockwise.
        var pts=[];
        for(var j=0;j<=16;j++){
            var angle=(-111+j*93/16)*Math.PI/180;
            pts.push([x+13*Math.cos(angle),y+13*Math.sin(angle)]);
        }
        motionArrow(pts);
    }
    function springBetween(a,b) {
        var dx=b[0]-a[0],dy=b[1]-a[1],len=Math.sqrt(dx*dx+dy*dy);
        var nx=-dy/len,ny=dx/len;
        function at(t,side) {return [a[0]+dx*t+nx*side,a[1]+dy*t+ny*side];}
        var pts=[a,at(.13,0)];
        for(var j=0;j<14;j++){
            var amplitude=4.0;
            if(j%2===0){amplitude=-amplitude;}
            pts.push(at(.13+(j+.5)*(.63/14),amplitude));
        }
        pts.push(at(.76,0),b);
        path(pts,transfer,1.13,null,false);
    }
    header("a",5,12,"Movement at the lashing");
    // Front elevation. The cross marks +Y into the page.
    var ital=app.textFonts.getByName("TimesNewRomanPS-ItalicMT");
    line(239,143,253.74,143,ink,.45);
    line(239,143,239,128.26,ink,.45);
    path([[255.24,143],[251.94,144.6],[252.86,143],[251.94,141.4]],null,0,ink,true);
    path([[239,126.76],[240.6,130.06],[239,129.14],[237.4,130.06]],null,0,ink,true);
    circle(239,143,2.95,[258,319,255],ink);
    line(237.25,141.25,240.75,144.75,ink,.53);
    line(237.25,144.75,240.75,141.25,ink,.53);
    label(257.5,145.6,"X",9/1.055,ital,ink);
    label(236.2,124,"Z",9/1.055,ital,ink);
    label(236.1,154.5,"Y",9/1.055,ital,ink);
    
    label(56,31,"Standard J77",10,bold,ink,"center");
    label(167,31,"Ledger J497",10,bold,ink,"center");
    // Separate the originally coincident joints in the sketch so that the
    // zero-length multi-directional lashing is visible between the culms.
    var first=[55,66],second=[166,82];
    pole(53.5,96,56.3,40,2.45);
    pole(139,71.2,210,99.6,2.4);
    springBetween(first,second);
    label(108,65,"L29",9,bold,transfer,"center");
    circle(first[0],first[1],2.35,transfer,null); circle(second[0],second[1],2.35,transfer,null);
    if(st.translation_m[0]<=0 || ld.translation_m[0]<=0 || st.translation_m[2]>=0 || ld.translation_m[2]>=0){throw new Error("Unexpected translation direction");}
    if(st.rotation_rad[1]<=0 || ld.rotation_rad[1]<=0){throw new Error("Rotation sign changed");}
    motionArrow([[56,66],[78,66]]);
    motionArrow([[49.5,69],[49.5,96]]);
    rotationArrow(first[0],first[1]);
    jointLabel(72,77,"u","x,77","",9.2);
    jointLabel(20,91,"u","z,77","",9.2);
    jointLabel(68,50,"\u03b8","y,77","",9.2);
    motionArrow([[166,87],[190,87]]);
    motionArrow([[166,85],[166,105]]);
    rotationArrow(second[0],second[1]);
    jointLabel(193,89,"u","x,497","",9.2);
    jointLabel(172,103,"u","z,497","",9.2);
    jointLabel(177,66,"\u03b8","y,497","",9.2);

    var dzStandard=1000*st.translation_m[2], dzLedger=1000*ld.translation_m[2];
    jointLabel(16,125,"u","z,77"," = "+signed(dzStandard,3)+" mm",10.3);
    jointLabel(127,125,"u","z,497"," = "+signed(dzLedger,3)+" mm",10.3);
    label(115,147,"Relative vertical movement  "+signed(1000*slip,3)+" mm",10.6,bold,transfer,"center");

    // Free bodies. All arrows are forces or end couples acting ON the joint.
    // Shift neighboring arrows apart for legibility. The numerical balance
    // below each sketch is evaluated in global coordinates at the joint.
    var transom=[188,55,46], gravity=[137,90,40], beamColor=[56,56,54];
    function termColor(k) {
        if (k===2) {return transfer;}
        if (k===3) {return transom;} if(k===4) {return gravity;}
        return beamColor;
    }
    function legendItem(x,text,tone) {
        line(x,162,x+10,162,tone,1.8);
        label(x+13,165,text,9.3,regular,tone);
    }
    legendItem(7,"Beam end",beamColor);
    legendItem(75,"L29",transfer);
    legendItem(117,"L371",transom);
    legendItem(169,"Self-weight",gravity);
    function actionArrow(pts,tone) {
        path(pts,tone,1.15,null,false);
        var n=pts.length, start=pts[n-2], tip=pts[n-1];
        var dx=tip[0]-start[0], dy=tip[1]-start[1], length=Math.sqrt(dx*dx+dy*dy);
        dx/=length; dy/=length;
        var bx=tip[0]-dx*4.6, by=tip[1]-dy*4.6;
        path([tip,[bx-1.8*dy,by+1.8*dx],[bx+1.8*dy,by-1.8*dx]],null,0,tone,true);
    }
    function actionAt(x,y,component,value,tone) {
        if (value===0) {return;}
        var sign = value>0 ? 1 : -1;
        if (component===2) {
            var pts=[];
            for (var j=0;j<=22;j++) {
                // Clockwise on this X-Z elevation is a positive Y moment.
                var angle=(-145+sign*j*228/22)*Math.PI/180;
                pts.push([x+7*Math.cos(angle),y+7*Math.sin(angle)]);
            }
            actionArrow(pts,tone);
        } else {
            var dx=component===0?9*sign:0, dy=component===1?-9*sign:0;
            actionArrow([[x-dx,y-dy],[x+dx,y+dy]],tone);
        }
    }
    function freeBody(x,y,id,component) {
        var vertical=id==="J77", rec=actions[id];
        var sources=vertical?["Below","Above"]:["Left","Right"];
        if(vertical) {
            pole(x,y-26,x,y+26,2.2);
            actionAt(x,y+18,component,rec.Below[component],beamColor);
            actionAt(x,y-18,component,rec.Above[component],beamColor);
        } else {
            pole(x-33,y,x+33,y,2.2);
            actionAt(x-24,y,component,rec.Left[component],beamColor);
            actionAt(x+24,y,component,rec.Right[component],beamColor);
        }
        var lx=vertical ? x+17 : x, ly=vertical ? y : y-17;
        line(x,y,lx,ly,pale,.5,[1.4,1.4]);
        actionAt(lx,ly,component,rec.Lashing[component],transfer);
        if(!vertical) {
            line(x,y,x+12,y+10,pale,.5,[1.4,1.4]);
            actionAt(x+12,y+10,component,rec.Transom[component],transom);
        }
        if(component===1) {
            var wx=vertical ? x-16 : x, wy=vertical ? y : y+17;
            line(x,y,wx,wy,pale,.5,[1.4,1.4]);
            actionAt(wx,wy,component,rec.Applied[component],gravity);
        }
        circle(x,y,2.1,beamColor,null);
        check(rec[sources[0]][component]+rec[sources[1]][component]+rec.Lashing[component]+rec.Transom[component]+rec.Applied[component]+rec.Reaction[component],0);
        check(rec.Reaction[component],0);
        if(component!==1) {check(rec.Applied[component],0);}
    }
    function balancePanel(letter,title,x,y,component,decimals) {
        layer=doc.layers.add();
        layer.name=letter.toUpperCase()+" \u2022 "+title;
        header(letter,x,y+12,title);
        var joints=["J77","J497"];
        var arms=[["Below","Above"],["Left","Right"]];
        var cx=[x+62,x+190];
        for(var j=0;j<2;j++) {
            label(cx[j],y+31,(j===0?"Standard  ":"Ledger  ")+joints[j],10.1,bold,ink,"center");
            freeBody(cx[j],y+64,joints[j],component);
        }
        var vertical=component===1;
        var cols=vertical?[x+46,x+99,x+143,x+185,x+223]:[x+56,x+111,x+161,x+213];
        var headings=["Below / left","Above / right","L29","L371","Weight"];
        for (var k=0;k<cols.length;k++) {
            label(cols[k],y+(k<2?101:107),headings[k],8.5,regular,termColor(k),"center");
            if(k<2) label(cols[k],y+110,k===0?"(b) / (l)":"(a) / (r)",7.4,regular,termColor(k),"center");
        }
        line(x+2,y+112,x+264,y+112,[18,18,18],.52,[3,2]);
        for(j=0;j<2;j++) {
            var yy=y+126+j*18, r=actions[joints[j]];
            label(x+2,yy,joints[j],9.4,bold);
            var directionSuffix = [[" (b)"," (a)","","",""],[" (l)"," (r)","","",""]];
            var values=[r[arms[j][0]][component],r[arms[j][1]][component],r.Lashing[component],r.Transom[component],r.Applied[component]];
            for(k=0;k<cols.length;k++) {
                label(cols[k],yy,signed(values[k],decimals)+directionSuffix[j][k],8.7,regular,termColor(k),"center");
            }
            label(x+264,yy,"\u2248 0",10.2,regular,ink,"right");
        }
    }
    balancePanel("b","Vertical force balance (N)",282,0,1,2);
    balancePanel("c","Moment balance (N\u00b7m)",5,177,2,3);
    balancePanel("d","Horizontal force balance (N)",282,177,0,3);

    var out = job ? new Folder(job.output) : new Folder(folder.parent + "/figures");
    if(!out.exists){out.create();}
    var masters = new Folder(out + "/illustrator");
    if(!masters.exists){masters.create();}
    var ai = new IllustratorSaveOptions();ai.pdfCompatible=true;ai.compressed=true;
    doc.saveAs(new File(masters+"/worked_lashing_balance.ai"),ai);
    // The publication PDF is made directly from the matching PDF-compatible AI
    // master with prepare_lashing_pdf.py, preserving the same vector operands.
    // The SVG companion is made from the final PDF by export_balance_svg.py.
    var svgOpts=new ExportOptionsSVG(); svgOpts.fontType=SVGFontType.OUTLINEFONT; svgOpts.embedRasterImages=true; svgOpts.coordinatePrecision=4;
    doc.exportFile(new File(out+"/worked_lashing_balance.svg"),ExportType.SVG,svgOpts);
    doc.close(SaveOptions.DONOTSAVECHANGES);
})();
