%% reach to 20% of max signal
clear;clc;
Rname  = ['PID_example'];
load([Rname '_raw.mat']);
PID.aveS = [];
PID.aveL = [];
PID.fs   = [];
PID.fl   = [];
tl       = 1.5;
PID.time = [-0.5:1/PID.fsample:tl]';
bs = round([0.2 0.05].*PID.fsample); % baseline 
bm = round( tl * PID.fsample);
ds = round([-0.5 tl].*PID.fsample);

for j = 1:length(PID.trial)
    m  = PID.trialinfo(j,3);
    zp = PID.trialinfo(j,1:2);
    mi = mean(PID.trial{j}(3:4,m-bs(1):m-bs(2)),2); % % -200 ~ -50 baseline
    ma = max(PID.trial{j}(3:4,m:m+bm),[],2);
    PID.fs(j,:) = (PID.trial{j}(3,zp(1)+ds(1):zp(1)+ds(2)) - mi(1))/(ma(1) - mi(1)); % normalization based on baseline and max(0~1.5)
    PID.fl(j,:) = (PID.trial{j}(4,zp(2)+ds(1):zp(2)+ds(2)) - mi(2))/(ma(2) - mi(2));
end
PID.fs = PID.fs';
PID.fl = PID.fl';
PID.aveS = squeeze(mean(PID.fs,2));
PID.aveL = squeeze(mean(PID.fl,2));
% %
PID.TS = 0.20; % 20% of the max
n = size(PID.fs,2);
for j = 1:n
    % onset in short tube
    half1 = PID.fs(1,j);
    i        = 1;
    while  half1 < PID.TS
        i  = i + 1; half1        = PID.fs(i,j);
    end
    PID.Th(j,1) = PID.time(i-1)+(PID.TS-PID.fs(i-1,j))*(PID.time(i)-PID.time(i-1))/(PID.fs(i,j)-PID.fs(i-1,j));
    % onset in long tube
    half2        = PID.fl(1,j);
    i            = 1;
    while  half2 < PID.TS
        i   = i+1; half2   = PID.fl(i,j);
    end
    PID.Th(j,2) = PID.time(i-1)+(PID.TS-PID.fl(i-1,j))*(PID.time(i)-PID.time(i-1))/(PID.fl(i,j)-PID.fl(i-1,j));
    % SOA
    PID.Th(j,3) = (PID.Th(j,2)-PID.Th(j,1)); 
end
% %
for j = 1:length(PID.trial)
    tinfo = PID.trialinfo(j,1:2);
    PID.Q1(j,1)    = mean(PID.trial{j}(1,tinfo(1):tinfo(1)+round(PID.fsample*1))) ; % Q1 in short tube
    PID.Q1(j,2)    = mean(PID.trial{j}(2,tinfo(2):tinfo(2)+round(PID.fsample*1))) ; % Q1 in long tube 
end
% %
save([Rname,'_P20.mat'],'PID');

