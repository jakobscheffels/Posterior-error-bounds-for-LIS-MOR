clearvars
addpath src\
%% Parameters
rng(41)


beam_bool = true;
tunnel = true;
fixed={'true'};
L = 200;
E = 35e9;
D = 6.2;
nele = 800;

BC_dofs=[];
theta = L/2;
mu_q = 300e5;
delta_q = 1;
sigma_q = mu_q*delta_q;

k_vector = zeros(nele+1,1);
k1=33000e3;
k2=5000e3;
k_vector(1:nele/2)=k1.*ones(nele/2,1);
k_vector(nele/2+1:end)=k2.*ones(nele/2+1,1);

t = 0.35;
zeta = 1/7;

Parameters({'beam_bool','BC_dofs','fixed','L','nele','E','D','theta','sigma_q','mu_q','k_vector','zeta','t','tunnel'},...
    {beam_bool,BC_dofs,fixed,L,nele,E,D,theta,sigma_q,mu_q,k_vector,zeta,t,tunnel});
load Parameters.mat


%% Setup of the problem

LIP_Setup({'gamma_obs'},{0.05^2});
load('LIP_Setup.mat')

%% Generalized eigenvectors / LIS basis
S_obs=chol(gamma_obs,"lower");
[Omega,Delta,Phi]=svd((S_obs\G)*S_pr);
%V = S_pr*omega;
[delta,V,W,~] = calculateLISBasis();
%[~,state_samples]=gen_samples(100);
%save LIS_Basis_Beam.mat V W K mu_f state_samples
[u,s,v]=svd(gamma_prior_f);
t = rank(gamma_prior_f);
P = u(:,1:t)*u(:,1:t)';
P_bot = eye(size(P))-P;

%% Mean samples
N_rep = 1;

% Generate sample
[~,state_sample]=gen_samples(N_rep);

d_f_ROM=zeros(1,m);
d_f_OLR=zeros(1,m);

p_ROM =zeros(1,m);
p_OLR = zeros(1,m);

C1_ROM = zeros(1,m);
C1_OLR = zeros(1,m);
HessErr_ROM = zeros(1,m);
HessErr_OLR = zeros(1,m);
b_ROM = eps.*ones(1,m);
b_OLR = eps.*ones(1,m);

for i=1:m

    %% LIS reduced operator
    [gamma_pos_ROM{i},G_ROM_cell{i},d_f_ROM(i)]=solveReducedModel(V(:,1:i),W(:,1:i)); 
    p_ROM(i)=norm(gamma_pos_ROM{i}-gamma_pos,2);
    

    %% Spantini Reduction
    [gamma_pos_OLR{i},G_OLR_cell{i},d_f_OLR(i)]=solveOLRA(V(:,1:i),W(:,1:i));
    p_OLR(i)=norm(gamma_pos_OLR{i}-gamma_pos,2);

    %% Error constants
    G_hat=G_ROM_cell{i};
    HessErr_ROM(i)=norm((S_obs\(G-G_hat))*S_pr,2);
    
    preHess = (S_obs\G)*S_pr;
    preHessROM = (S_obs\G_hat)*S_pr;
    preHessOLR = (S_obs\G_OLR_cell{i})*S_pr;

    HessErr_OLR(i)= norm(preHess-preHessOLR,2);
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
        b_ROM(i)=norm(Omega(:,1:i)*Omega(:,1:i)'*(S_obs\G)*P_bot*K*(V(:,1:i)/R)*sqrt(Delta(1:i,1:i)'*Delta(1:i,1:i)),2)*norm(1,2);
    end

end

%% Posterior Mean Analysis

error_ROM = zeros(N_rep,m);
error_OLR = zeros(N_rep,m);

mu_tilde = meanCalculation(G,zeros(m,1));

C2_ROM = zeros(1,m);
C2_OLR = zeros(1,m);

L_dagger = S_pr'/(S_pr*S_pr');

for j=1:N_rep
    ysam = C*state_sample(:,j)+sqrt(gamma_obs)*randn(m,1);
    % Full model mean
    mu_full = meanCalculation(G,ysam);

    for i = 1:m
        % LIS approximation
        mu_ROM = meanCalculation(G_ROM_cell{i},ysam);


        % Spantini approximation
        mu_OLR = meanCalculation(G_OLR_cell{i},ysam);

        error_ROM(j,i) = norm(mu_full-mu_ROM);
        error_OLR(j,i) = norm(mu_full-mu_OLR);

        %% Bounds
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

width = 14.5;
height = 6;
alpha = 0.25;
ROM_color = (1-alpha)*[0.4660 0.6740 0.1880]+alpha*[1 1 1];
OLR_color = (1-alpha)*[0.8500 0.3250 0.0980]+alpha*[1 1 1];

figure
t = tiledlayout(1,2,"TileSpacing","compact","Padding","compact");

nexttile;
semilogy(delta,"LineWidth",2)
set(gca,"FontSize",20)
title("Singular values $\delta_i$","Interpreter","latex","FontSize",28)
xlabel("$i$","Interpreter","latex")
axis([1 10 1e-16 1e2])
yticks([10^(-15) 10^(-10) 10^(-5) 10^0])

nexttile;
semilogy(b_ROM,"x","Color",ROM_color,"LineWidth",2,"MarkerSize",8)
set(gca,"FontSize",20)
hold on
semilogy(b_OLR,"o","Color",OLR_color,"LineWidth",2)
semilogy(HessErr_ROM,"Color",ROM_color,"LineWidth",2)
semilogy(HessErr_OLR,"Color",OLR_color,"LineWidth",2)
axis([1 10 1e-16 1e2])
yticks([10^(-15) 10^(-10) 10^(-5) 10^0])
title("$S_{\mathrm{obs}}^{-1}(G-\hat{G}(r))S_{\mathrm{pr}}$ error and bound","Interpreter","latex","FontSize",28)
legend("ROM bound","OLR bound","ROM","OLR","Interpreter","Latex","Location","southwest")
legend boxoff
xlabel("Approximation rank $r$","Interpreter","latex")

set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0.5 0.5 width height]);
set(gcf, 'PaperUnits', 'inches');
set(gcf, 'PaperSize', [width height]);

exportgraphics(gcf, 'hessTunnel.pdf', 'ContentType', 'vector');


figure
t = tiledlayout(1,2, 'Padding', 'compact', 'TileSpacing', 'compact');

ax1 = nexttile;
semilogy(C2_ROM.*b_ROM,"x","Color",ROM_color,"LineWidth",2,"MarkerSize",8)
set(gca,'FontSize',20)
box off
hold on
semilogy(C2_OLR.*b_OLR,"o","Color",OLR_color,"LineWidth",2)
semilogy(mean_ROM,'Color',ROM_color,'LineWidth',2)
semilogy(mean_OLR,'Color',OLR_color,'LineWidth',2)
%semilogy(mean_Sta,'LineWidth',2)

legend('ROM bound','OLR bound','ROM','OLR','Location','southwest')
legend boxoff
title('$\mu_{\mathrm{pos}}$ error and bound','Interpreter','latex','FontSize',28)
axis([1 10 1e-5 1e23])
yticks([10^(-5) 10^0 10^5 10^10 10^15 10^20])
xlabel('Approximation rank $r$','Interpreter','latex')

% Second plot
ax = nexttile;
semilogy(C1_ROM.*b_ROM,"x","Color",ROM_color,"LineWidth",2,"MarkerSize",8)
set(gca,'FontSize',20)
box off
hold on
semilogy(C1_OLR.*b_OLR,"o","Color",OLR_color,"LineWidth",2)
semilogy(p_ROM,'Color',ROM_color,'LineWidth',2)
semilogy(p_OLR,'Color',OLR_color,'LineWidth',2)
%semilogy(sqrt(d_f_Sta),'LineWidth',2)
title('$\Gamma_{\mathrm{pos}}$ error and bound for $p=\infty$','Interpreter','latex','FontSize',28)
%ylabel('F$\ddot{o}$rstner distance','Interpreter','latex')
xlabel('Approximation rank $r$','Interpreter','latex')
legend('ROM bound','OLR bound','ROM','OLR','Location','southwest')
legend boxoff
axis([1 10 1e-5 1e23])
yticks([10^(-5) 10^0 10^5 10^10 10^15 10^20])

set(gcf, 'Units', 'inches');
set(gcf, 'Position', [0.5 0.5 width height]);
set(gcf, 'PaperUnits', 'inches');
set(gcf, 'PaperSize', [width height]);

exportgraphics(gcf, 'posTunnel.pdf', 'ContentType', 'vector');