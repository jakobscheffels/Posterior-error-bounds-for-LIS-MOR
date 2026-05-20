clear all
addpath src\

rng(42)
load plate_no_hole.mat

nodes = size(coordinatesFEM,1);
num_ele = size(elementsFEM,1);
ndof = 2*nodes;

Y_bottom = min(coordinatesFEM(:,2));
tol = 1e-8;
plate_width = max(coordinatesFEM(:,1))-min(coordinatesFEM(:,1));

bottom_nodes = find(abs(coordinatesFEM(:,2) - Y_bottom) < tol);
dofs_bottom = zeros(2*size(bottom_nodes,1),1);
for i=1:size(bottom_nodes,1)
    dofs_bottom(2*i-1) = 2.*bottom_nodes(i)-1;
    dofs_bottom(2*i) = 2.*bottom_nodes(i);
end
coords_bottom = coordinatesFEM(bottom_nodes,:);

Y_top = max(coordinatesFEM(:,2));
top_nodes = find(abs(coordinatesFEM(:,2)-Y_top)<tol);
dofs_top = zeros(2*size(top_nodes,1),1);
dofs_topY = zeros(size(top_nodes,1),1);
for i=1:size(top_nodes,1)
    dofs_top(2*i-1)=2.*top_nodes(i)-1;
    dofs_top(2*i)=2.*top_nodes(i);
    dofs_topY(i)=2.*top_nodes(i);
end
coords_top = coordinatesFEM(top_nodes,:);
plate_height = coords_top(1,2)-coords_bottom(1,2);


%% Loading 
l_c = 0.3*plate_width;
mu=1e6;
delta=0.3;
mu_q = zeros(length(top_nodes),1);

nSegments = length(top_nodes)-1;
len = zeros(nSegments,1);
x_mid = zeros(nSegments,1);
for i=1:nSegments
    x_left = coordinatesFEM(top_nodes(i),1);
    x_right = coordinatesFEM(top_nodes(i+1),1);
    x_mid(i) = (x_right+x_left)/2;
    len(i)=x_right-x_left;
end
sigma = delta*mu;
B = zeros(nSegments,nSegments);
for i=1:nSegments
    for j=1:nSegments
        B(i,j)=sigma^2*exp(-abs(x_mid(i)-x_mid(j))/l_c);
    end
    mu_q(i:i+1)=mu_q(i:i+1)+len(i)/2.*[mu;mu];
end
L = chol(B,"lower");
z=randn(nSegments,1);
q_realization = mu+L*z;

N_rep = 1;
q_mean = mu+L*randn(nSegments,N_rep);
F_mean = zeros(ndof,N_rep);

F = zeros(size(F_mean));
mu_f = zeros(ndof,1);

for i=1:nSegments
    node_left = top_nodes(i);
    node_right = top_nodes(i+1);
    L_seg = coordinatesFEM(node_right,1)-coordinatesFEM(node_left,1);
    f_local = q_realization(i)*L_seg/2 * [1;1];

    F(dofs_top(2*i))=F(dofs_top(2*i))+f_local(1);
    F(dofs_top(2*(i+1)))=F(dofs_top(2*(i+1)))+f_local(2);

   
    f_local = q_mean(i,:).*L_seg/2.*[1;1];
    F_mean(dofs_top(2*i),:)=F_mean(dofs_top(2*i),:)+f_local(1,:);
    F_mean(dofs_top(2*(i+1)),:)=F_mean(dofs_top(2*(i+1)),:)+f_local(2,:);
end
mu_f(dofs_topY)=mu_q;
% for plotting
F_full = F;


%% IP Parameters
num_col = 2;
num_rows = 3;
gamma_obs = 2e-4;

m = num_col*num_rows;
m=6;

hx = plate_width/(num_col+1);
hy = plate_height/(num_rows+1);
m_pos = zeros(m,2);
m_dofs = zeros(m,1);
for i=1:num_col
    for j=1:num_rows
        posX = coords_bottom(1,1)+i*hx;
        posY = coords_bottom(1,2)+j*hy;
        [idx,D]=knnsearch(coordinatesFEM,[posX posY]);
        m_pos((i-1)*num_rows+j,:)=coordinatesFEM(idx,:);
        m_dofs((i-1)*num_rows+j)=idx;
    end
end

% at top 
m_pos = randi([1,17],1,m);
m_pos = unique(m_pos);

while ~(size(unique(m_pos),2)==m)
    m_pos=[m_pos, randi([1,17],1,m-size(m_pos,2))];
    m_pos = unique(m_pos);
end

m_pos=sort(m_pos);
m_dofs = dofs_topY(m_pos);
m_dofs = sort(m_dofs);

gamma_obs = gamma_obs.^2*eye(m);
S_obs = sqrt(gamma_obs);

gamma_prior_q=zeros(nSegments,nSegments);
x_coords_top = coords_top(:,1);
for i = 1:nSegments
    for j=1:nSegments
        gamma_prior_q(i,j)=sigma^2*exp(-abs((x_coords_top(i)+x_coords_top(i+1))/2-((x_coords_top(j)+x_coords_top(j+1))/2))/l_c);
    end
end
S_q = chol(gamma_prior_q,"lower");
S_pr = zeros(ndof,size(S_q,1));
S_pr (dofs_topY(1:end-1),:)=L_seg/2.*S_q;
S_pr(dofs_topY(2:end),:) =S_pr(dofs_topY(2:end),:)+L_seg/2.*S_q;
gamma_prior_f = zeros(ndof,ndof);
gamma_prior_f(dofs_topY(1:end-1),dofs_topY(1:end-1))=L_seg/2.*gamma_prior_q;
gamma_prior_f(dofs_topY(2:end),dofs_topY(2:end))=gamma_prior_f(dofs_topY(2:end),dofs_topY(2:end))+L_seg/2.*gamma_prior_q;
gamma_prior_full = gamma_prior_f;
gamma_prior_f(dofs_bottom,:)=[];
gamma_prior_f(:,dofs_bottom)=[];
S_pr (dofs_bottom,:)=[];

%m_pos = randi(nodes,m,1);
%m_pos = sort(m_pos);
C = zeros(m,ndof);
%C(1:m,2.*sort(m_dofs))=eye(m);
C (:,m_dofs)=eye(m);
C (:,dofs_bottom)=[];

%% --- Load mesh ---
% Mesh file should contain:
% nodes      -> N x 2 array of [x y] coordinates
% elements   -> M x 4 array of node indices for quads
%load('plate_hole.mat');  

Nnodes = size(coordinatesFEM,1);
Nelements = size(elementsFEM,1);
ndof = 2*Nnodes;

%% Elemental degree of freedom table
elementDofs = zeros(Nelements,8);
for i = 1:Nelements
    idx = elementsFEM(i,:);
    for j=1:4
        elementDofs(i,2*j-1:2*j)=[2*idx(j)-1 2*idx(j)];
    end
end

%% --- Material properties ---
E  = 210e9;  % Young's modulus [Pa]
nu = 0.3;    % Poisson's ratio

%% --- Gauss points for 2x2 integration ---
K = zeros(ndof,ndof);
for i=1:Nelements
    Ke = elementalStiffnessPlate(coordinatesFEM(elementsFEM(i,:)',:),E,nu);
    idx = elementDofs(i,:);
    K(idx,idx)=K(idx,idx)+Ke;
end

%% Apply Boundary Condition
K(dofs_bottom,:)=[];
K(:,dofs_bottom)=[];
F(dofs_bottom)=[];
mu_f(dofs_bottom)=[];
F_mean(dofs_bottom,:)=[];

G = K\C';
G = G';

gamma_pos = gamma_prior_f-gamma_prior_f*G'*((G*gamma_prior_f*G'+gamma_obs)\G)*gamma_prior_f';

%% --- Solve ---
U = K\F;
Y = C*U+S_obs*randn(m,1);
G=C/K;

Y_mean = G*F_mean+S_obs*randn(m,N_rep);

mu_pos = mu_f+ gamma_pos*G'*(gamma_obs\(Y-G*mu_f));

U_full = zeros(ndof,1);
freeDofs = (1:1:ndof)';
freeDofs(dofs_bottom)=[];
[~,loc]=ismember(dofs_topY,freeDofs);

U_full(freeDofs)=U;

top_v_free = intersect(freeDofs,dofs_topY);

%% Approximations 


[Omega,Delta,Phi]=svd((S_obs\G)*S_pr);
%delta=diag(delta);
%V = K*C'*((C*C')\S_obs)*phi(:,1:m)*delta(1:m,1:m);
V = S_pr*Phi(:,1:m);
W = G'*((S_obs\Omega(:,1:m))/Delta(1:m,1:m));
%V = gamma_prior*W;
delta = diag(Delta);

[u,s,v]=svd(gamma_prior_f);
t = rank(gamma_prior_f);
P = u(:,1:t)*u(:,1:t)';
P = eye(size(P));
P_bot = eye(size(P))-P;

W = P*W;

% OLR
d_f_Sp = zeros(1,m);
p_OLR = zeros(1,m);

for r=1:m
    G_r = G*V(:,1:r)*W(:,1:r)';
    G_OLR_cell{r}=G_r;
    gamma_pos_OLR{r} = gamma_prior_f-gamma_prior_f*G_r'*((G_r*gamma_prior_f*G_r'+gamma_obs)\G_r)*gamma_prior_f';
    d_f_Sp(r)=foerstnerDistance(gamma_pos_OLR{r},gamma_pos,W);
    p_OLR(r)=norm(gamma_pos-gamma_pos_OLR{r},2);
end

% LIS
d_f_ROM = zeros(1,m);
p_ROM = zeros(1,m);
pHessROM = eps.*ones(1,m);
bound_ROM = eps.*ones(1,m);
C1_ROM = zeros(1,m);
b_ROM = zeros(1,m);
b_OLR = zeros(1,m);
for r=1:m
    K_hat = W(:,1:r)'*K*V(:,1:r);
    G_hat = C*V(:,1:r)*(K_hat\W(:,1:r)');
    G_ROM_cell{r}=G_hat;
    gamma_pos_ROM{r} = gamma_prior_f-gamma_prior_f*G_hat'*((G_hat*gamma_prior_f*G_hat'+gamma_obs)\G_hat)*gamma_prior_f';
    d_f_ROM(r)=foerstnerDistance(gamma_pos_ROM{r},gamma_pos,W);
    p_ROM(r)=norm(gamma_pos_ROM{r}-gamma_pos,2);
    %% Error constants
    G_hat=G_ROM_cell{r};
    HessErr_ROM(r)=norm((S_obs\(G-G_hat))*S_pr,2);
    
    preHess = (S_obs\G)*S_pr;
    preHessROM = (S_obs\G_hat)*S_pr;
    preHessOLR = (S_obs\G_OLR_cell{r})*S_pr;
    i=r;
    HessErr_OLR(r)= norm(preHess-preHessOLR,2);
    norm_hess = norm(preHess,2);
    norm_hess_ROM = norm(preHessROM,2);
    norm_hess_OLR = norm(preHessOLR,2);

    R = sqrt(Delta(1:i,1:i)'*Delta(1:i,1:i))*W(:,1:i)'*K*V(:,1:i);

    C1_ROM(i) = norm(S_pr,2)^2*(norm((eye(m)+preHess*preHess')\preHess,2)+ ...
    norm_hess_ROM*norm_hess*(norm_hess_ROM+norm_hess) ...
    +norm((eye(m)+preHessROM*preHessROM')\preHessROM,2));
    C1_OLR(i) = norm(S_pr,2)^2*(norm((eye(m)+preHess*preHess')\preHess,2)+ ...
    norm_hess_OLR*norm_hess*(norm_hess_OLR+norm_hess) ...
    +norm((eye(m)+preHessOLR*preHessOLR')\preHessOLR,2));
    if i<m
        b_ROM(i)=norm(sqrt(Delta(i+1:end,i+1:end)'*Delta(i+1:end,i+1:end)),2)+...
            norm(Omega(:,i+1:end)*Omega(:,i+1:end)'*(S_obs\C)*(V(:,1:i)/R)*sqrt(Delta(1:i,1:i)'*Delta(1:i,1:i)),2)*norm(1,2)+...
            norm(Omega(:,1:i)*Omega(:,1:i)'*(S_obs\G)*P_bot*K*(V(:,1:i)/R)*sqrt(Delta(1:i,1:i)'*Delta(1:i,1:i)),2)*norm(1,2);
        b_OLR(i)=norm(sqrt(Delta(i+1:end,i+1:end)'*Delta(i+1:end,i+1:end)),2);
    else
        
        %b_ROM(i)=max(eps,norm(Omega(:,1:i)*Omega(:,1:i)'*(S_obs\G)*P_bot*K*(V(:,1:i)/R)*sqrt(Delta(1:i,1:i)'*Delta(1:i,1:i)),2)*norm(1,2));
        %b_ROM(i)=eps;
    end
end




%% Posterior mean
error_ROM=zeros(N_rep,m);
error_OLR=zeros(N_rep,m);
C2_ROM = zeros(1,m);
C2_OLR = zeros(1,m);

L_dagger = (S_pr'*S_pr)\S_pr';

for j=1:N_rep
    mu_full = mu_f+ gamma_pos*G'*(gamma_obs\(Y_mean(:,j)-G*mu_f));
    ysam = Y_mean(:,j);
    for r=1:m
        G_hat = G_ROM_cell{r};
        mu_LI = mu_f+gamma_prior_f*G_hat'*((G*gamma_prior_f*G'+gamma_obs)\(Y_mean(:,j)-G_hat*mu_f));
        G_hat = G_OLR_cell{r};
        mu_OLR = mu_f+gamma_prior_f*G_hat'*((G*gamma_prior_f*G'+gamma_obs)\(Y_mean(:,j)-G_hat*mu_f));

        error_ROM(j,r) = norm(mu_full-mu_LI,2);
        
        error_OLR(j,r) = norm(mu_full-mu_OLR,2);

        %% Bounds
        i=r;
        C2_ROM(i)=C1_ROM(i)*norm(G'*(S_obs\(ysam-G*mu_f)),2)+...
            norm(gamma_pos_ROM{i}*G'/S_obs,2)*norm(L_dagger*mu_f,2)+...
            norm(gamma_pos_ROM{i}*L_dagger',2)*norm(S_obs\(ysam-G_ROM_cell{i}*mu_f),2);

        C2_OLR(i)=C1_OLR(i)*norm(G'*(S_obs\(ysam-G*mu_f)),2)+...
            norm(gamma_pos_OLR{i}*G'/S_obs,2)*norm(L_dagger*mu_f,2)+...
            norm(gamma_pos_OLR{i}*L_dagger',2)*norm(S_obs\(ysam-G_OLR_cell{i}*mu_f),2);
    end
end

mean_ROM = mean(error_ROM,1);
mean_OLR = mean(error_OLR,1);


%% PLOTS

width = 7.25;
height = 6;
alpha = 0.25;
ROM_color = (1-alpha)*[0.4660 0.6740 0.1880]+alpha*[1 1 1];
OLR_color = (1-alpha)*[0.8500 0.3250 0.0980]+alpha*[1 1 1];

figure;

semilogy(delta,"LineWidth",2)
set(gca,"FontSize",20)
box off
title("Singular values $\delta_i$","Interpreter","latex","FontSize",28)
xlabel("$i$","Interpreter","latex")
axis([1 6 1e-1 5*1e1])
%yticks([10^(-15) 10^(-10) 10^(-5) 10^0])

set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0.5 0.5 width height]);
set(gcf, 'PaperUnits', 'inches');
set(gcf, 'PaperSize', [width height]);

exportgraphics(gcf, 'deltaPlate.pdf', 'ContentType', 'vector');

fig = figure;
%fig.Color=[.97 .97 .97];
semilogy(b_ROM(1:end-1),"x","Color",ROM_color,"LineWidth",2,"MarkerSize",8)
%set(gca,"FontSize",20,"Color",[.97 .97 .97])
set(gca,"FontSize",20)
box off
hold on
semilogy(b_OLR(1:end-1),"o","Color",OLR_color,"LineWidth",2)
semilogy(HessErr_ROM(1:end),"Color",ROM_color,"LineWidth",2)
semilogy(HessErr_OLR(1:end),"Color",OLR_color,"LineWidth",2)
%axis([1 5.1 1e-1 5*1e1])
axis([1 6 1e-15 5*1e1])
yticks([10^(-15) 10^(-10) 10^(-5) 10^0])
title("$S_{\mathrm{obs}}^{-1}(G-\hat{G}(r))S_{\mathrm{pr}}$ error and bound","Interpreter","latex","FontSize",28)
legend("ROM bound","OLR bound","ROM","OLR","Interpreter","Latex","Location","southwest")
legend boxoff
xlabel("Approximation rank $r$","Interpreter","latex")

set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0.5 0.5 width height]);
set(gcf, 'PaperUnits', 'inches');
set(gcf, 'PaperSize', [width height]);

%set(gcf,'InvertHardcopy','off')
%print(gcf,'HessPlateZoom5.png','-dpng','-r600')


exportgraphics(gcf, 'hessPlate.pdf', 'ContentType', 'vector');

figure;
%semilogy(mean_ROM,'Color',ROM_color,'LineWidth',2)
semilogy(C2_ROM(1:end-1).*b_ROM(1:end-1),"x","Color",ROM_color,"LineWidth",2,"MarkerSize",8)
set(gca,'FontSize',20)
box off
hold on
semilogy(C2_OLR(1:end-1).*b_OLR(1:end-1),"o","Color",OLR_color,"LineWidth",2)
semilogy(mean_ROM(1:end-1),'Color',ROM_color,'LineWidth',2)
semilogy(mean_OLR(1:end-1),'Color',OLR_color,'LineWidth',2)
%semilogy(mean_Sta,'LineWidth',2)

legend('ROM bound','OLR bound','ROM','OLR','Location','northwest')
%legend("ROM","OLR","Location","southwest")
legend boxoff
title('$\mu_{\mathrm{pos}}$ error and bound','Interpreter','latex','FontSize',28)
%title('$\mu_{\mathrm{pos}}$ error','Interpreter','latex','FontSize',28)
axis([1 5 1e4 1e20])
%yticks([10^(-10) 10^(-5) 10^0 10^5 10^10 10^15])
xlabel('Approximation rank $r$','Interpreter','latex')

set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0.5 0.5 width height]);
set(gcf, 'PaperUnits', 'inches');
set(gcf, 'PaperSize', [width height]);

exportgraphics(gcf, 'meanPlate.pdf', 'ContentType', 'vector');

% Second plot
figure;
semilogy(C1_ROM(1:end-1).*b_ROM(1:end-1),"x","Color",ROM_color,"LineWidth",2,"MarkerSize",8)
%semilogy(p_ROM,'Color',ROM_color,'LineWidth',2)
set(gca,'FontSize',20)
box off
hold on
semilogy(C1_OLR(1:end-1).*b_OLR(1:end-1),"o","Color",OLR_color,"LineWidth",2)
semilogy(p_ROM(1:end-1),'Color',ROM_color,'LineWidth',2)
semilogy(p_OLR(1:end-1),'Color',OLR_color,'LineWidth',2)
%semilogy(sqrt(d_f_Sta),'LineWidth',2)
title('$\Gamma_{\mathrm{pos}}$ error and bound for $p=\infty$','Interpreter','latex','FontSize',28)
%title('$\Gamma_{\mathrm{pos}}$ error for $p=\infty$','Interpreter','latex','FontSize',28)
%ylabel('F$\ddot{o}$rstner distance','Interpreter','latex')
xlabel('Approximation rank $r$','Interpreter','latex')
legend('ROM bound','OLR bound','ROM','OLR','Location','southwest')
%legend('ROM','OLR','Location','southwest')
legend boxoff
axis([1 5 1e4 1e20])
%yticks([10^(-10) 10^(-5) 10^0 10^5 10^10 10^15 10^20])

set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0.5 0.5 width height]);
set(gcf, 'PaperUnits', 'inches');
set(gcf, 'PaperSize', [width height]);

exportgraphics(gcf, 'covPlate.pdf', 'ContentType', 'vector');

function df = foerstnerDistance(gamma1,gamma_pos,W)
    %load LIP_Setup.mat gamma_pos
    %load LIS_Basis.mat W
  
    % Calculate cholesky factor of projected covariances
    L = chol(W'*gamma1*W,'lower');
    R = chol(W'*gamma_pos*W,'lower');
    %L = chol(gamma1,'lower');
    %R = chol(gamma_pos,'lower');
    % Solve for generalized eigenvalues
    df=gen_eigenvalue(L,R);
    df(abs(df)<eps)=[];
    % Evaluate squared Foerstner distance
    df = dot(log(df),log(df));
end

function delta = gen_eigenvalue(L,R)
    % Solve for generalized eigenvalues using SVD
    tmp = L'/R';
    [~,S,~]=svd(tmp);
    delta = diag(S).^2;
end