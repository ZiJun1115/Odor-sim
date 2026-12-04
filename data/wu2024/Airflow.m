% % Code for calculating sniff parameters, including speed, duration, 
% volunme, and estimated SOA
clear;
r = 1;
L = 10;
for s = 1
    filename = 'airflow_example';
    if exist([filename,'.mat'])
        load([filename,'.mat']); 
        % %
        output.detail(r,1:16,1:3) = sniff.trialinfo(:,5:7);
        output.detail(r,1:8,4)   =  sniff.trialinfo(1:8,6)==sniff.trialinfo(1:8,7);
        output.detail(r,9:16,4)  =  sniff.trialinfo(9:16,5)==sniff.trialinfo(9:16,6);
        output.detail(r,9:16,5)  =  sniff.trialinfo(9:16,5)==sniff.trialinfo(9:16,7);
        % % sniff parameters in the discrimination task
        for i =1:8
            tws = [0,1];
            if sniff.trialinfo(i,3)-sniff.trialinfo(i,1) < 1.0*sniff.fsample
                tws = [0, (sniff.trialinfo(i,3)-sniff.trialinfo(i,1))./sniff.fsample];
            end
            tw = sniff.trialinfo(i,1) + round(tws*sniff.fsample);
            output.sniff(r,i,1) = mean(sniff.trial{i}(1,tw(1):tw(2)));   % inhale speed  in the first sniff

            tws = [0,1];
            if sniff.trialinfo(i,4)-sniff.trialinfo(i,2) < 1.0*sniff.fsample
                tws = [0, (sniff.trialinfo(i,4)-sniff.trialinfo(i,2))./sniff.fsample];
            end
            tw = sniff.trialinfo(i,2) + round(tws*sniff.fsample);
            output.sniff(r,i,2) = mean(sniff.trial{i}(1,tw(1):tw(2)));   % inhale speed  in the second sniff
            output.sniff(r,i,3) = (sniff.trialinfo(i,3)-sniff.trialinfo(i,1))./sniff.fsample; %  inhale duration in the first sniff
            output.sniff(r,i,4) = (sniff.trialinfo(i,4)-sniff.trialinfo(i,2))./sniff.fsample; %  inhale duration in the second sniff
            output.sniff(r,i,5) = 478*L/mean(output.sniff(r,i,1:2));              % SOA of each trial  
            output.sniff(r,i,6) = mean(sniff.trial{i}(1,sniff.trialinfo(i,1):sniff.trialinfo(i,3)));   % inhale volumn  in the first sniff
            output.sniff(r,i,7) = mean(sniff.trial{i}(1,sniff.trialinfo(i,2):sniff.trialinfo(i,4)));   % inhale volumn  in the second sniff
        end
        % % sniff parameters in the order judgment task
        for i =9:16
            tws = [0,1];
            if sniff.trialinfo(i,3)-sniff.trialinfo(i,1) < 1.0 * sniff.fsample
                tws = [0, (sniff.trialinfo(i,3)-sniff.trialinfo(i,1))./sniff.fsample];
            end
            tw = sniff.trialinfo(i,1) + round(tws*sniff.fsample);
            output.sniff(r,i,1) = mean(sniff.trial{i}(1,tw(1):tw(2)));
            output.sniff(r,i,3) = (sniff.trialinfo(i,3)-sniff.trialinfo(i,1))./sniff.fsample;
            output.sniff(r,i,5) = 478*L/mean(output.sniff(r,i,1));
            output.sniff(r,i,6) = mean(sniff.trial{i}(1,sniff.trialinfo(i,1):sniff.trialinfo(i,3)));   % inhale volumn  in the first sniff
        end
        % summary of single subject's data
        output.total(r,1) = s;                                                                           % subject's ID
        output.total(r,2) = sniff.trialinfo(1,5);                                               % condition: CT-->DMTS or DMTS-->CT
        output.total(r,3) = mean(output.detail(r,1:8,4));                             % Aaccuracy in discrimination task
        output.total(r,4) = mean(output.detail(r,9:16,4));                           % Accuracy in order judgment task
        output.total(r,5) = mean(output.detail(r,9:16,5));                           % proportion of primacy-related olfactory percepts
        output.total(r,6) = mean(mean(output.sniff(r,1:8,1:2)));                 % average inhale speed in discrimination task
        output.total(r,7) = mean(mean(output.sniff(r,1:8,3:4)))*1000;       % average inhale duration in discrimination task
        output.total(r,8) = mean(mean(output.sniff(r,9:16,1)));                 % average inhale speed in order judgment task
        output.total(r,9) = mean(mean(output.sniff(r,9:16,3)))*1000;        % average inhale duration in order judgment task
        output.total(r,14) = squeeze(std(mean(output.sniff(r,1:8,1:2),3),0,2));     % stand error of Q for per subject
        output.total(r,17) = squeeze(std(output.sniff(r,1:8,5),0,2));            % stand error of SOA for per subject
        output.total(r,15) = mean(output.sniff(r,1:8,5));                               % mean SOA based on single trials in discrimination task
        output.total(r,16) = mean(output.sniff(r,9:16,5));                              % mean SOA based on single trials in order judgment task
        output.total(r,18) = mean(output.sniff(r,1:8,1));                                   % average inhale speed in the first sniff
        output.total(r,19) = mean(output.sniff(r,1:8,2));                                    % average inhale speed in the secondt sniff
        output.total(r,20) = mean(output.sniff(r,1:8,3))*1000;                          % average inhale duration in the  first sniff
        output.total(r,21) = mean(output.sniff(r,1:8,4))*1000;                          % average inhale duration in the second sniff
        output.total(r,22) = mean(output.sniff(r,1:8,6));                                      % average inhale volumn in the first sniff
        output.total(r,23) = mean(output.sniff(r,1:8,7));                                       % average inhale volumn in the second sniff
         output.total(r,24) = mean([squeeze(output.sniff(r,1:16,1)),squeeze(output.sniff(r,1:8,2))]);       % average inhale volumn in the second sniff
         output.total(r,25) = std([squeeze(output.sniff(r,1:16,1)),squeeze(output.sniff(r,1:8,2))]);             % average inhale volumn in the second sniff
        r=r+1;
    end  
end
output.total(:,10) = 478*L./output.total(:,6);  % mean SOA  in order judgment task in subject level
output.total(:,11) = 478*L./output.total(:,8);  % mean SOA in order judgment task in subject level
output.total(:,12) = output.total(:,10)./output.total(:,7); 
output.total(:,13) = output.total(:,11)./output.total(:,9);
save('Group.mat','output');
