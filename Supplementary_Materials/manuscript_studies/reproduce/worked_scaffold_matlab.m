function worked_scaffold_matlab(inputPath,outputDir,magnification)
% Redraw the controlled scaffold from archived FEM fields or the native k00 tables.
if nargin < 3, magnification = 20; end
validateattributes(magnification,{'numeric'},{'scalar','real','finite','positive'});
if ~isfolder(outputDir), mkdir(outputDir); end
if isfolder(inputPath)
    d=readCase(inputPath);
    save(fullfile(outputDir,'worked_scaffold_fields.mat'),'d','-v7');
else
    s=load(inputPath,'d'); d=s.d;
end
assert(any(strcmpi(listfonts,'Times New Roman')));
ink=[.13 .19 .22]; quiet=[.38 .42 .43]; plum=[.50 .23 .42];
f=figure('Visible','off','Color','w','Units','points','Position',[0 0 532.8 576.8],...
    'DefaultAxesFontName','Times New Roman','DefaultTextFontName','Times New Roman',...
    'DefaultTextColor',ink,'DefaultAxesFontSize',9,'DefaultTextFontSize',9,...
    'DefaultAxesXColor',ink,'DefaultAxesYColor',ink,'DefaultAxesLineWidth',.55);
cleanup=onCleanup(@()close(f));
front=abs(d.xyz(:,2)-min(d.xyz(:,2)))<1e-9;
back=abs(d.xyz(:,2)-max(d.xyz(:,2)))<1e-9;
frontBeam=all(front(d.beams),2); rearBeam=all(back(d.beams),2);
frontLink=all(front(d.links),2);
ledger=d.refined;
joint=indices(d.joints,"J497"); stand=indices(d.joints,"J77");
transom=indices(d.joints,"J1069");
assert(d.pointJoint==transom && d.pointLoad==1);
assert(all(d.xyz(transom,:)==d.xyz(joint,:)));
assert(front(joint) && nnz(ledger)==40);
peak=indices(d.joints,"J1361"); uz=1000*d.displacement(:,3);
assert(uz(peak)==min(uz) && abs(uz(peak)+48.5201)<.001);
P=d.xyz(:,[1 3]);
Q=project(d.xyz);
Qdef=project(d.xyz+magnification*d.displacement);
isL29=all(sort(d.links,2)==sort([joint stand]),2);
assert(nnz(isL29)==1 && frontLink(isL29));
tag(f,7,565,'(a)   Load and restraints');
tag(f,276,565,sprintf('(b)   FEM vertical displacement (%g%s)',magnification,char(215)));
% Ground pins and wall ties are displayed at their actual projected coordinates.
ax=plan(f,[12 356 240 190],[-1.73 12.64 -1.12 11.40]);
draw(ax,Q,d.beams(rearBeam,:),[.64 .68 .69],.47,'-');
draw(ax,Q,d.beams(~frontBeam&~rearBeam,:),[.62 .67 .67],.40,'-');
draw(ax,Q,d.beams(frontBeam,:),[.25 .31 .33],.56,'-');
draw(ax,Q,d.beams(ledger,:),ink,1.30,'-');
ground=unique(Q(d.ground,:),'rows');
for k=1:size(ground,1)
    p=ground(k,:); polygon=[p;p+[-.115 -.18];p+[.115 -.18];p];
    plot(ax,polygon(:,1),polygon(:,2),'Color',quiet,'LineWidth',.58);
    plot(ax,p(1)+[-.15 .15],p(2)+[-.21 -.21],'Color',quiet,'LineWidth',.45);
end
plot(ax,Q(d.putlog,1),Q(d.putlog,2),'d','MarkerSize',3.0,'MarkerFaceColor','w',...
    'MarkerEdgeColor',ink,'LineWidth',.55);
p=Q(transom,:);
arr(ax,p+[0 2.56],p,plum,.54,.18,.75);
text(ax,p(1),p(2)+2.93,'1 kN at J1069','Color',plum,'FontWeight','bold',...
    'FontSize',9,'HorizontalAlignment','center','Clipping','off');
% Project global unit vectors using the same camera as the ledger.
key=flat(f,[232 343 46 38],[0 46 0 38]);
origin=[21.94 8.49];
directions=project(eye(3));
lengths=[14.61 11.44 14.5];
colours=[.929 .110 .141; 0 .682 .937; .553 .776 .247];
labels={'X','Y','Z'}; labelShift=[4.1 .35;-4.6 1.7;-.4 4.4];
for axisIndex=1:3
    vector=directions(axisIndex,:);
    tip=origin+lengths(axisIndex)*vector/norm(vector);
    arr(key,origin,tip,colours(axisIndex,:),3.30,1.56,.45);
    location=tip+labelShift(axisIndex,:);
    text(key,location(1),location(2),labels{axisIndex},'FontAngle','italic',...
        'FontSize',9,'HorizontalAlignment','center','Clipping','off');
end
plot(key,origin(1),origin(2),'.','Color',ink,'MarkerSize',6);
f5tip=project([13 0 d.xyz(joint,3)]);
leader(ax,f5tip,f5tip+[.23 .62],f5tip+[.62 .62],'F5','left',ink);
dim(ax,project([0 0 0])+[0 -.72],project([13 0 0])+[0 -.72],[0 -.23],[0 -.04],'13.0 m','h');
dim(ax,project([0 0 0])+[-.84 0],project([0 0 9.5])+[-.84 0],[-.19 0],[-.10 0],'9.5 m','v');
% Both panels use the archived orthographic camera and identical geometric units.
axb=plan(f,[273 355 249 192],[-1.65 12.68 -.44 11.64]);
draw(axb,Q,d.beams,[.65 .69 .69],.52,':');
draw(axb,Qdef,d.links(~isL29,:),[.48 .53 .53],.47,'-');
bounds=[min(uz),max(uz)];
assert(abs(bounds(1)+48.520115)<1e-5 && abs(bounds(2)-2.090748)<1e-5);
% Each successive segment is coloured by the linear interpolation of its end DOFs.
palette=interp1([bounds(1) -24 0 bounds(2)],[.11 .26 .34;.29 .50 .53;.55 .63 .63;.70 .42 .22],linspace(bounds(1),bounds(2),120));
drawField(axb,Qdef,d.beams(rearBeam,:),uz,bounds,palette,.65);
drawField(axb,Qdef,d.beams(~frontBeam&~rearBeam,:),uz,bounds,palette,.55);
drawField(axb,Qdef,d.beams(frontBeam,:),uz,bounds,palette,.83);
markerColour=[.22 .23 .25];
linkEnds=Qdef([stand joint],:);
plot(axb,linkEnds(:,1),linkEnds(:,2),'-o','LineWidth',.65,'MarkerSize',1.9,...
    'MarkerFaceColor','w','Color',markerColour);
leader(axb,Qdef(peak,:),[-.62 6.70],[-1.55 6.70],'J1361','left',[.19 .24 .27]);
mid=mean(linkEnds,1);
plot(axb,[mid(1) 6.74 7.35],[mid(2) 10.96 10.96],'-','Color',markerColour,'LineWidth',.56);
picSpring(axb,[7.51 11.36],[7.51 10.56],markerColour);
text(axb,7.81,10.96,'L29','Color',markerColour,'FontSize',9.2,'VerticalAlignment','middle');
plot(axb,Qdef(peak,1),Qdef(peak,2),'o','MarkerSize',3.35,'Color',ink,'MarkerFaceColor','w','LineWidth',.65);
% One key per independent variable or symbol.
axk=flat(f,[12 332 250 17],[0 250 0 17]);
plot(axk,5,10,'^','MarkerSize',4.1,'MarkerFaceColor','w','Color',quiet); text(axk,11,10,'Pinned base');
plot(axk,73,10,'d','MarkerSize',3.6,'MarkerFaceColor','w','Color',ink); text(axk,79,10,'Putlog');
plot(axk,[132 145],[10 10],'Color',ink,'LineWidth',1.25); text(axk,150,10,'Front ledger F5');
axk=flat(f,[279 332 241 17],[0 241 0 17]);
plot(axk,[0 16],[10 10],':','Color',quiet,'LineWidth',.85);
text(axk,20,10,'Undeformed');
scaleBar(f,[366 344 137 4],bounds,palette);
% Unamplified response profiles at the front ledger joints.
ids=unique(d.beams(ledger,:)); [x,order]=sort(P(ids,1)); ids=ids(order);
assert(numel(ids)==41 && all(diff(x)>0) && any(ids==joint));
tag(f,7,307,'(c)   FEM response along the loaded ledger');
chartX=[36 212 390]; chartW=125;
prof={1e6*d.displacement(ids,1),uz(ids),1000*d.rotationY(ids)};
ylims={[36.10 36.55],[-24 4],[-22 22]};
ytick={[36.1 36.3 36.5],[-20 -10 0],[-20 0 20]};
ynames={['Horizontal displacement (' char(181) 'm)'],'Vertical displacement (mm)','Rotation about Y (mrad)'};
for k=1:3
    a=graph(f,[chartX(k) 229 chartW 48],[0 13],ylims{k},[0 4 8 13],ytick{k});
    plot(a,[0 13],[0 0],'-','LineWidth',.38,'Color',[.74 .77 .77]);
    plot(a,[P(joint,1) P(joint,1)],ylims{k},':','LineWidth',.7,'Color',plum);
    plot(a,x,prof{k},'-','LineWidth',1.05,'Color',ink);
    plot(a,x(ids==joint),prof{k}(ids==joint),'o','MarkerSize',3.5,...
        'MarkerFaceColor','w','MarkerEdgeColor',plum,'LineWidth',.8);
    title(a,ynames{k},'FontSize',9.1,'FontWeight','normal','Interpreter','none');
    if k==2, xlabel(a,'Distance along ledger (m)','FontSize',9.2); end
end
tag(f,7,190,'(d)   Properties assigned to the beam elements');
% Each beam is coloured by its own assigned property. The three scales are independent.
anchors={...
    [.80 .84 .81;.55 .69 .65;.21 .43 .44;.07 .20 .24],... % modulus
    [.87 .84 .77;.72 .62 .48;.53 .37 .22;.28 .18 .12],... % diameter
    [.83 .86 .88;.62 .69 .76;.32 .42 .54;.14 .22 .32]};  % thickness
panelX=[8 187 366];
names={'Elastic modulus (GPa)','Outer diameter (mm)','Wall thickness (mm)'};
interior={[7 11],[55 75],[5 7.5]};
for k=1:3
    cm=interp1([0 .28 .65 1],anchors{k},linspace(0,1,96));
    x0=panelX(k);
    heading=flat(f,[x0 165 157 14],[0 157 0 14]);
    text(heading,78.5,7,names{k},'FontSize',9.9,'HorizontalAlignment','center','Interpreter','none');
    a=plan(f,[x0 40 157 122],[-.68 12.11 -.40 11.05]);
    v=d.properties(:,k); limits=[min(v),max(v)];
    ix=1+round((size(cm,1)-1)*(v-limits(1))/diff(limits));
    assert(all(ix>=1 & ix<=size(cm,1)));
    for mask={rearBeam,~frontBeam&~rearBeam,frontBeam}
        subset=mask{1};
        for band=reshape(unique(ix(subset)),1,[])
            draw(a,Q,d.beams(subset & ix==band,:),cm(band,:),1.04,'-');
        end
    end
    propertyKey(f,[x0+10 26 138 5],limits,interior{k},cm);
end
set(f,'InvertHardcopy','off','PaperUnits','points','PaperPosition',[0 0 532.8 576.8],...
    'PaperSize',[532.8 576.8]);
savefig(f,fullfile(outputDir,'worked_scaffold_case.fig'));
print(f,fullfile(outputDir,'worked_scaffold_case.pdf'),'-dpdf','-painters','-r300');
print(f,fullfile(outputDir,'worked_scaffold_case.svg'),'-dsvg','-painters');
print(f,fullfile(outputDir,'worked_scaffold_case.png'),'-dpng','-r170');
end

function xy=project(coords)
% Identical rigid orthographic basis to the original MATLAB scaffold drawings.
az=25; el=15;
xy=coords*[cosd(az) sind(az)*sind(el); -sind(az) cosd(az)*sind(el); 0 cosd(el)];
end
function i=indices(names,query)
[ok,i]=ismember(query,names); assert(all(ok,'all'));
end
function tag(f,x,y,s)
a=annotation(f,'textbox','Units','points','Position',[x y-8 260 14],...
    'String',s,'FitBoxToText','off','LineStyle','none','Margin',0,...
    'FontName','Times New Roman','FontWeight','bold','FontSize',11.2,'Color',[.13 .19 .22],'Interpreter','none');
a.VerticalAlignment='middle';
end
function a=flat(f,b,range)
a=axes(f,'Units','points','Position',b,'Visible','off','XLim',range(1:2),'YLim',range(3:4));
hold(a,'on');
end
function a=plan(f,b,range)
a=flat(f,b,range); a.DataAspectRatio=[1 1 1];
end
function a=graph(f,b,xl,yl,xt,yt)
a=axes(f,'Units','points','Position',b,'XLim',xl,'YLim',yl,'XTick',xt,'YTick',yt,...
    'Color','w','Box','off','Layer','top','TickDir','out','TickLength',[.024 .024],...
    'FontSize',8.7,'FontName','Times New Roman','LineWidth',.5);
hold(a,'on');
end
function draw(a,P,ends,col,lw,ls)
if isempty(ends), return; end
x=reshape(P(ends,1),size(ends)); y=reshape(P(ends,2),size(ends));
x(:,3)=nan; y(:,3)=nan;
plot(a,reshape(x.',[],1),reshape(y.',[],1),'LineWidth',lw,'LineStyle',ls,'Color',col);
end
function arr(a,tail,tip,c,h,w,lw)
n=(tip-tail)/norm(tip-tail); o=[-n(2) n(1)]; base=tip-h*n;
plot(a,[tail(1),base(1)],[tail(2),base(2)],'-','Color',c,'LineWidth',lw);
p=[tip;base+w*o;base-w*o]; patch(a,p(:,1),p(:,2),c,'LineStyle','none');
end
function dim(a,start,stop,tick,shift,label,orient)
c=[.50 .54 .54];
plot(a,[start(1) stop(1)],[start(2) stop(2)],'-','Color',c,'LineWidth',.4);
for p=[start;stop].'
    q=p.';
    plot(a,q(1)+[-1 1]*tick(1),q(2)+[-1 1]*tick(2),'-','Color',c,'LineWidth',.45);
end
mid=(start+stop)/2+shift;
if orient=='h'
    text(a,mid(1),mid(2)-.02,label,'HorizontalAlignment','center','VerticalAlignment','top','FontSize',8.7);
else
    text(a,mid(1)-.09,mid(2),label,'Rotation',90,'HorizontalAlignment','center','VerticalAlignment','bottom','FontSize',8.7);
end
end
function leader(a,p,b,e,str,alignment,c)
plot(a,[p(1) b(1) e(1)],[p(2) b(2) e(2)],'-','Color',c,'LineWidth',.56);
if alignment=="left" && e(1)>b(1)
    text(a,e(1)+.09,e(2),str,'HorizontalAlignment','left','VerticalAlignment','middle','FontSize',9.2,'Color',c);
else
    text(a,e(1),e(2)+.11,str,'HorizontalAlignment','left','VerticalAlignment','bottom','FontSize',9.2,'Color',c);
end
end
function picSpring(a,p,q,c)
span=q-p; perp=[-span(2) span(1)]/norm(span);
t=[0 .12 .21 .33 .45 .57 .69 .81 .90 1]'; lateral=[0 0 1 -1 1 -1 1 -1 0 0]';
j=p+t.*span+.113*lateral.*perp;
plot(a,j(:,1),j(:,2),'-','Color','w','LineWidth',2.2);
plot(a,j(:,1),j(:,2),'-','Color',c,'LineWidth',.85);
plot(a,[p(1) q(1)],[p(2) q(2)],'o','MarkerSize',2.0,'LineWidth',.5,'MarkerFaceColor','w','Color',c);
end
function drawField(a,coords,edges,v,b,cm,width)
t=(0:8)/8; s=(t(1:end-1)+t(2:end))/2;
p=edges(:,1); q=edges(:,2);
x=coords(p,1)+(coords(q,1)-coords(p,1)).*t; y=coords(p,2)+(coords(q,2)-coords(p,2)).*t;
val=v(p)+(v(q)-v(p)).*s; ix=max(1,min(size(cm,1),1+round((size(cm,1)-1)*(val-b(1))/diff(b))));
x0=x(:,1:end-1); x1=x(:,2:end); y0=y(:,1:end-1); y1=y(:,2:end);
for k=reshape(unique(ix),1,[])
    ok=(ix==k); n=nnz(ok); xx=[x0(ok),x1(ok),nan(n,1)].'; yy=[y0(ok),y1(ok),nan(n,1)].';
    plot(a,xx(:),yy(:),'-','Color',cm(k,:),'LineWidth',width);
end
end
function propertyKey(f,box,b,interior,cm)
a=flat(f,box,[b 0 1]);
x=linspace(b(1),b(2),size(cm,1)+1)'; n=numel(x); i=(1:n-1)';
patch(a,'Faces',[i i+1 i+1+n i+n],'Vertices',[x zeros(n,1);x ones(n,1)],...
   'FaceVertexCData',cm,'FaceColor','flat','EdgeColor','none');
ticks=[b(1) interior b(2)];
for j=1:numel(ticks)
    tick=ticks(j);
    if j==1 || j==numel(ticks), label=sprintf('%.1f',tick); else, label=sprintf('%g',tick); end
    plot(a,[tick tick],[-.40 0],'Color',[.29 .35 .36],'LineWidth',.45,'Clipping','off');
    text(a,tick,-.70,label,'FontSize',8.8,'HorizontalAlignment','center','VerticalAlignment','top','Clipping','off');
end
end
function scaleBar(f,position,b,cm)
a=flat(f,position,[b 0 1]); xs=linspace(b(1),b(2),size(cm,1)+1)';
n=numel(xs); ix=(1:n-1)';
patch(a,'Faces',[ix ix+1 ix+1+n ix+n],'Vertices',[xs zeros(n,1);xs ones(n,1)],...
    'FaceVertexCData',cm,'FaceColor','flat','EdgeColor','none');
ticks=[b(1) -32 -16 b(2)];
for k=1:4
    if k==1, str=sprintf('%.1f',ticks(k)); elseif k==4, str=sprintf('+%.1f',ticks(k));
    else, str=sprintf('%d',ticks(k)); end
    plot(a,[ticks(k) ticks(k)],[-.40 0],'-','Color',[.30 .34 .34],'LineWidth',.44,'Clipping','off');
    text(a,ticks(k),-.60,str,'HorizontalAlignment','center','VerticalAlignment','top','FontSize',8.5,'Clipping','off');
end
plot(a,[0 0],[0 1.20],'-','Color',[.27 .32 .32],'LineWidth',.5,'Clipping','off');
text(a,0,1.30,'0','HorizontalAlignment','center','VerticalAlignment','bottom','FontSize',7.9,'Clipping','off');
text(a,b(2)+.063*diff(b),.55,'mm','FontSize',8.8,'Clipping','off');
end


function d=readCase(dir)
get=@(f)readtable(fullfile(dir,f),'VariableNamingRule','preserve','TextType','string');
j=get('Joint_coordinate_FEM.csv'); m=get('Member.csv'); l=get('Link.csv'); p=get('Panel.csv');
r=get('Joint_results_FEM.csv'); r=r(r.Load_Case=="COMBO_SW_IL_WL",:);
assert(height(j)==height(r) && numel(unique(r.Joint_ID))==height(j));
q=indices(r.Joint_ID,j.Joint_ID);
d.joints=j.Joint_ID;
d.displacement=r{q,{'Disp_U1_m','Disp_U2_m','Disp_U3_m'}};
d.rotationY=r.Rot_R2_rad(q); d.xyz=j{:,{'X','Y','Z'}};
d.beams=indices(j.Joint_ID,[m.Start_Joint_ID,m.End_Joint_ID]);
d.links=indices(j.Joint_ID,[l.Original_Joint_ID,l.Offset_Joint_ID]);
assert(all(p.Loading_kN_per_m2==0)); p=p(p.Loading_kN_per_m2>0,:);
d.panel=indices(j.Joint_ID,[p.Joint_1_ID,p.Joint_2_ID,p.Joint_3_ID,p.Joint_4_ID]);
d.pressure=p.Loading_kN_per_m2; d.highlight=indices(j.Joint_ID,"J497");
d.properties=[m.Elastic_Modulus_MPa/1000,m.Diameter_mm,m.Thickness_mm];
d.ground=(j.Z==0 | j.Connection_Type=="bracing-base-offset");
d.putlog=logical(j.has_putlog);
assert(all(j.restrain_U1(d.putlog)==1 & j.restrain_U2(d.putlog)==1 & j.restrain_U3(d.putlog)==0));
assert(any(d.ground) && any(d.putlog));
assert(all(abs(d.displacement(d.ground,:))<1e-12,'all'));
assert(all(abs(d.displacement(d.putlog,1:2))<1e-12,'all'));
d.refined=m.Member_Type=="Ledger_F5"; assert(nnz(d.refined)==40);
assert(isempty(d.pressure));
panelShare=zeros(height(j),1);
for k=1:height(p)
    v=d.xyz(d.panel(k,:),:); area=norm(cross(v(2,:)-v(1,:),v(4,:)-v(1,:)));
    panelShare(d.panel(k,:))=panelShare(d.panel(k,:))+area*d.pressure(k)/4;
end
work=j.working_load_kN-panelShare; hit=j.impact_load_kN;
assert(all(hit==0)); d.pointJoint=find(work>0); d.pointLoad=work(d.pointJoint);
assert(j.Joint_ID(d.pointJoint)=="J1069" && d.pointLoad==1);
end
