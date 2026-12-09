function bp_run 
global net outputlog inpools outpools hidpools patn trpatn tstpatn;
global binarylog runparams PDPAppdata cascadeinit;
[options,data,cpno,N,cepoch, lepoch,patfield,orig_tss,orig_tce,appflag] = initialize_params;
logoutflag = 0;
freqrange = {};
if ~isempty(outputlog) || ~isempty(net.outputfile)
    [logoutflag freqrange] = getloggingdetails(runparams.process);
end
PDPAppdata.stopprocess = [];
inpools = find(strcmpi( {net.pool.type},'input'));
hidpools = find(strcmpi({net.pool.type},'hidden'));
outpools = find(strcmpi({net.pool.type},'output'));
updatecount = 0;
lgraincount = 1;
for iter = cepoch:lepoch
    pause(0);
    net.epochno = iter;
    net.tss = orig_tss;
    net.tce = orig_tce;    
    if iter > cepoch
       patn = getpatternrange(data,options);  %gets fresh pattern range for next epoch          
       if strcmpi(runparams.process,'test')    
          tstpatn = patn;
       else
          trpatn = patn;
       end
    end    
    if iter == lepoch && ~isempty(runparams.range)
        N = runparams.range(2,1);
    end
    for p = cpno: N
        pno = patn(p);
        abort = PDPAppdata.stopprocess;
        if ~isempty(abort)
           PDPAppdata.stopprocess = [];            
           if strncmpi(runparams.granularity,'epoch',...
              length(runparams.granularity)) || (p == 1)
              net.epochno = net.epochno - 1;
           end
           if PDPAppdata.gui
              update_display(patn(net.(patfield)));
           end
           PDPAppdata.(appflag) = 1;           
           return;
        end
        net.(patfield) = p;
        setpattern(pno,data,options);
        if (options.cascade)
           if net.cycleno == 0 && (isempty(cascadeinit) || cascadeinit == 0)
              initbreak = init_output(pno);
              if initbreak
                 PDPAppdata.(appflag) = 1;                   
                 return;
              end
           end
           cascadeinit = 0;
           breakind = cycle(options,pno,logoutflag,freqrange,appflag);
           if breakind && net.cycleno < options.ncycles
              if PDPAppdata.gui          
                 update_display(patn(net.(patfield)));
              end
              PDPAppdata.(appflag) = 1; 
              return;
           end
        else
           compute_output();           
        end
        compute_error(options);
        sumstats();
        if (options.lflag)
            compute_wed();
            if isequal(lower(options.lgrain(1)),'p')
               if isequal(options.lgrainsize,lgraincount)
                  if (options.follow)
                      change_weights_follow(options);
                  else
                      change_weights(options);
                  end
                      lgraincount = 1;                 
               else
                      lgraincount = lgraincount + 1;
               end
            end
        end 
        if logoutflag
           freq_index = find(ismember(lower(freqrange),{'pattern','patsbyepoch'}));
           freq = cellstr(freqrange);
               for fq = 1: numel(freq_index)
                   writeoutput(runparams.process,freq{freq_index(fq)});
               end
        end  
        if PDPAppdata.gui && strncmpi(runparams.granularity,'cycle',...
          length(runparams.granularity))
          update_display(patn(net.(patfield)));
          if strcmpi(runparams.mode,'step')
             PDPAppdata.(appflag) = 1;                          
             return;
          end            
        end        
        if PDPAppdata.gui && (strncmpi(runparams.granularity,'pattern',...
          length(runparams.granularity)) || strncmpi(runparams.granularity,...
          'cycle',length(runparams.granularity)))
          updatecount = update_display_step(updatecount,pno);
          if updatecount < 0 && p ~= N % 'step' mode
             PDPAppdata.(appflag) = 1;                          
             return;
          end            
        end
        net.cycleno = 0;
    end
    cpno = 1;
    trpatn = [];
    tstpatn = [];
    if (options.lflag) && isequal(lower(options.lgrain(1)),'e')
        if isequal(options.lgrainsize,lgraincount)
           if (options.follow)
              change_weights_follow(options);
           else
              change_weights(options);
           end
           lgraincount =1;
        else
            lgraincount = lgraincount+1;
        end
    end
    if logoutflag && ~isempty(strmatch('epoch',lower(freqrange)))
       writeoutput(runparams.process,'epoch');
    end    
    if PDPAppdata.gui && strncmpi(runparams.granularity,'epoch',...
       length(runparams.granularity))
       updatecount = update_display_step(updatecount,patn(net.(patfield)));     
    end
    if (strcmpi(options.errmeas,'sse') && (net.tss < options.ecrit)) || (strcmpi(options.errmeas,'cee') && (net.tce < options.ecrit))
       disp('Error criterion reached');
       if PDPAppdata.gui
          update_display(patn(net.(patfield)));
       end
       net.(patfield) = 0;
       break;
    end
    if PDPAppdata.gui && updatecount < 0 %when p==N for 'step' mode or 'stepping' through each epoch 
       break; % to check if binary output files need to be written
    end
    orig_tss = 0.0;
    orig_tce = 0.0;    
end
if PDPAppdata.gui
   update_display(-1);
end
PDPAppdata.(appflag) = 0;
if ~isempty(binarylog) && ~isempty(find(cell2mat({binarylog.logind}),1)) 
    writematfiles;
end

function [opts,dat,spat,npat,sepoch,lepoch,pfield,otss,otce,flag]= initialize_params
global net runparams patn trpatn tstpatn PDPAppdata rangelog cascadeinit
otss = 0.0;
otce = 0.0;
flag ='tstinterrupt_flag';
if PDPAppdata.gui && (~isequal(size(net.nancolor),[1 3]) || ...
   any(net.nancolor > 1) || any(net.nancolor < 0))
   fprintf(1,'net.nancolor has an invalid value,switching to default RGB triplet [0.97 0.97 0.97]\n');
   net.nancolor = [0.97 0.97 0.97];
end
if strcmpi(runparams.process,'test')
   opts = net.testopts;
   dat = PDPAppdata.testData;
   pfield = 'testpatno';
   if PDPAppdata.tstinterrupt_flag ~= 1
      tstpatn = getpatternrange(dat,opts);
   end
   patn = tstpatn;
   pnum = get(findobj('tag','tstpatlist'),'Value');      
   if strncmpi(runparams.mode,'run',length(runparams.mode))
      if (runparams.alltest) 
         net.testpatno = 1;
         npat = numel(dat);
         net.cycleno = 0;               
      else
         net.testpatno = find(patn==pnum,1);
         npat = net.testpatno;         
      end
   else
      if runparams.alltest
         if net.testopts.cascade
            if net.cycleno >= net.testopts.ncycles
               net.cycleno = 0;
            end
            if net.cycleno == 0 && (isempty(cascadeinit) || cascadeinit == 0 )
               net.testpatno = net.testpatno + 1;
               net.pss = 0;                            
            end             
         else
             net.testpatno = net.testpatno + 1;
             net.pss = 0;             
         end
         npat = numel(dat);
         if net.testpatno > npat
            net.testpatno = 1;
         end
         if net.testpatno == 1
            net.tss = 0;
            net.tce = 0;            
         end
         otss = net.tss;
         otce = net.tce;         
      else
         patselected = find(patn==pnum,1);
         if net.testopts.cascade
            if net.testpatno ~= patselected
               net.cycleno = 0;
               cascadeinit = 0;
            else
               if net.cycleno >= net.testopts.ncycles
                  net.cycleno = 0;
               end
            end
         end
         net.testpatno = patselected;         
         net.pss = 0;         
         npat = net.testpatno;
      end       
   end       
   if isempty(runparams.range)
      sepoch = net.epochno;
      lepoch = net.epochno;
      spat = net.testpatno;
   else
      spat = runparams.range(1,1);
      sepoch = runparams.range(1,2);
      lepoch = runparams.range(2,2);        
   end
else    
   opts = net.trainopts;
   pfield = 'trainpatno';
   dat = PDPAppdata.trainData;
   npat = numel(dat);
   if PDPAppdata.trinterrupt_flag
      otss = net.tss; % in interrupt mode, start with current tss
      otce = net.tce;      
   else
      trpatn = getpatternrange(dat,opts);
   end
   patn = trpatn;
   flag = 'trinterrupt_flag';
   net.trainpatno = net.trainpatno + 1;
   if net.trainpatno > numel(dat)
      net.trainpatno = 1;
   end
   if net.trainpatno == 1
      net.epochno = net.epochno + 1;
      otss = 0;
      otce = 0;      
   end   
   if isempty(runparams.range)   
      sepoch = net.epochno;
      if isempty(runparams.nepochs)
         lepoch = opts.nepochs + floor((sepoch-1)/opts.nepochs)*opts.nepochs;          
%          lepoch = sepoch + opts.nepochs - 1;
      else
         net.trainpatno = 1;
         lepoch = sepoch + runparams.nepochs - 1;
      end
      spat = net.trainpatno;
   else
      spat = runparams.range(1,1);
      sepoch = runparams.range(1,2);
      lepoch = runparams.range(2,2);
   end
end
rangelog = [spat sepoch];

function setpattern(pnum,patterns,procoptions)
global net inpools outpools;
pname = patterns(pnum).pname;
% resetchar ='@';
k=1;
for i=1:numel(inpools)
    inindx = inpools(i);
    nu = k+ net.pool(inindx).nunits-1;
    net.pool(inindx).activation = patterns(pnum).ipattern(k:nu);
    k = nu+1;
end
net.cpname = pname;
%set target
k=1;
for i=1:numel(outpools)
    outindx = outpools(i);
    nu = k+ net.pool(outindx).nunits-1;
    t = patterns(pnum).tpattern(k:nu);
    t(t==1) = procoptions.tmax;
    t(t==0) = 1 - procoptions.tmax;
    net.pool(outindx).target=t;
    k = nu+1;
end

function retbreak = init_output(pnum)
global net hidpools outpools runparams PDPAppdata cascadeinit;
non_input =[hidpools outpools];
retbreak = 0;
for i=1:numel(non_input)
    ind = non_input(i);
    ninp=repmat(0,1,net.pool(ind).nunits);
    for j=1:numel(net.pool(ind).proj)
        from = net.pool(ind).proj(j).frompool;
        sender= net.pool(strcmpi({net.pool.name},from));  % two pools should not have same name
        if strcmpi(sender.type,'input')
           continue;
        end
        ninp = ninp + (sender.activation * net.pool(ind).proj(j).weight');
    end
    net.pool(ind).netinput = ninp;
    net.pool(ind).activation = logistic(ninp);   
end
if PDPAppdata.gui && strncmpi(runparams.granularity,'cycle',...
   length(runparams.granularity))
   update_display(pnum);
   cascadeinit = 1;
   if strcmpi(runparams.mode,'step')
      retbreak = 1;
   end
end 

function retbreak = cycle(procopts,pnum,logflag,frange,appflag)
global net hidpools outpools runparams PDPAppdata;
non_input =[hidpools outpools];
drate = 1 - procopts.crate;
updatecount=0;
retbreak =0;
for nc=net.cycleno+1:procopts.ncycles
    net.cycleno=nc;
    for i=1:numel(non_input)
        ind = non_input(i);
        newinput=repmat(0,1,net.pool(ind).nunits);
        for j=1:numel(net.pool(ind).proj)
            from = net.pool(ind).proj(j).frompool;
            s = find(strcmpi({net.pool.name},from));
            if isempty(s)
               continue;
            else
               sender= net.pool(s);
            end
            if strcmpi(from,'bias')
                newinput = newinput + net.pool(ind).proj(j).weight';
                continue;
            end
            for k=1:numel(newinput)
                newinput(k) = newinput(k) + sum( sender.activation .* ...
                              net.pool(ind).proj(j).weight(k,:));
            end
        end
        net.pool(ind).netinput = procopts.crate * newinput + drate *...
                                                    net.pool(ind).netinput;
        net.pool(ind).activation = logistic(net.pool(ind).netinput);        
    end
    if logflag==1 && ~isempty(strmatch('cycle',lower(frange)))
       writeoutput(runparams.process,'cycle');
    end    
    if PDPAppdata.gui  && strncmpi(runparams.granularity,'cycle',...
       length(runparams.granularity))
       updatecount = update_display_step(updatecount,pnum);
       if updatecount < 0
          PDPAppdata.(appflag) = 1; 
          retbreak = 1;
          return;
       end       
    end
   abort = PDPAppdata.stopprocess;
   if ~isempty(abort)
       PDPAppdata.stopprocess = [];
       retbreak=1;
       break;
   end     
end

function retval = logistic(val)
retval = val;
retval(retval > 15.9357739741644) = 15.9357739741644; % returns 0.99999988;
retval(retval < -15.9357739741644) = -15.9357739741644; % returns 0.00000012
retval = 1.0 ./(1.0 + exp(-1 * retval));

function clear_wed()
global net;
for i=1:numel(net.pool)
    for j=1:numel(net.pool(i).proj)
        net.pool(i).proj(j).wed(:) = 0;%repmat(0,size(net.pool(i).proj(j).wed));
    end
end

function compute_output()
global net hidpools outpools;
non_input =[hidpools outpools];
for i=1:numel(non_input)
    ind = non_input(i);
    ninput = repmat(0,1,net.pool(ind).nunits);
    for j=1:numel(net.pool(ind).proj)
        from = net.pool(ind).proj(j).frompool;
        sender= net.pool(strcmpi({net.pool.name},from));  % two pools should not have same name
        z= sender.activation * net.pool(ind).proj(j).weight';
        ninput = ninput + z(1:end);
    end
    net.pool(ind).netinput = ninput;
    net.pool(ind).activation = logistic(ninput);
end


function compute_error(procoptions)
global net hidpools outpools;
for i=1:numel(net.pool)
    net.pool(i).error(:) = 0; %repmat(0,1,net.pool(i).nunits);
end
for i=1:numel(outpools)
    ind = outpools(i);
    t= net.pool(ind).target;
    net.pool(ind).error (t >=0 ) = t(t>=0) - net.pool(ind).activation(t>=0);
end
backpools =[outpools hidpools(end:-1:1)]; %order is important
for i=1:numel(backpools)
    ind = backpools(i);
    if i <= numel(outpools) && strcmpi(procoptions.errmeas,'cee') % when using cee, the scaling of the error is skipped for the output pools
       net.pool(ind).delta = net.pool(ind).error;
    else
       net.pool(ind).delta = net.pool(ind).error .* ...
                             net.pool(ind).activation .*...
                             (1 - net.pool(ind).activation);
    end
    for j=1:numel(net.pool(ind).proj)
        from = net.pool(ind).proj(j).frompool;
        s = strcmpi({net.pool.name},from);
        if strcmpi(net.pool(s).type,'input') 
           continue;
        end
        % hidden pools get part of their delta term determined recursively
        % from the delta terms of the pools to which they directly connect
        % to and weights of those connections
        net.pool(s).error = net.pool(s).error + (net.pool(ind).delta * ...
                       net.pool(ind).proj(j).weight);
    end
end

function sumstats()
global net outpools;
net.pss = 0.0;
net.pce = 0.0;
for i=1:numel(outpools)
    ind =outpools(i);
    t = net.pool(ind).error(net.pool(ind).target>=0);
    net.pss = net.pss + sum(t .* t);
    % for computing cross entropy error,use local variable 'act' to limit
    % values between 0.001 and 0.999, then logically index into 'act' for
    % getting logs of activation values for units that have target 1 or
    % 0.Sum of the logs evaluate to cross entropy error
    act = net.pool(ind).activation;
    act(act < 0.001) = 0.001;
    act(act > 0.999) = 0.999;
    ce = sum(log(act(net.pool(ind).target == 1))) + ...
         sum(log(1 - act(net.pool(ind).target == 0)));
    net.pce = net.pce - ce; % to make pce positive value;
end
net.tss = net.tss + net.pss;
net.tce = net.tce + net.pce;
 
function compute_wed()
global net outpools hidpools;
non_input =[hidpools outpools];
for i=1:numel(non_input)
    ind = non_input(i);
    for j=1:numel(net.pool(ind).proj)
        from = net.pool(ind).proj(j).frompool;
        s = strcmpi({net.pool.name},from);
        net.pool(ind).proj(j).wed = net.pool(ind).proj(j).wed + ...
        (net.pool(ind).delta' * net.pool(s).activation);
    end
end

function change_weights(opts)
global net hidpools outpools;
non_input =[hidpools outpools];
for i=1:numel(non_input)
    ind = non_input(i);
    for j=1:numel(net.pool(ind).proj)
        lr  = net.pool(ind).proj(j).lrate;
        if isnan(lr)
           lr = opts.lrate;
        end
        if (opts.wdecay)
           net.pool(ind).proj(j).dweight = lr * net.pool(ind).proj(j).wed  - ... 
                                            opts.wdecay * net.pool(ind).proj(j).weight + ...
                                            opts.momentum * net.pool(ind).proj(j).dweight;
        else
           net.pool(ind).proj(j).dweight = lr * net.pool(ind).proj(j).wed  + ... 
                                           opts.momentum * net.pool(ind).proj(j).dweight;
        end          
        net.pool(ind).proj(j).weight = net.pool(ind).proj(j).weight + ...
                                       net.pool(ind).proj(j).dweight;
        net.pool(ind).proj(j).wed(:) = 0; %repmat(0,size(net.pool(ind).proj(j).wed));      
    end
end

function change_weights_follow(opts)
global net hidpools outpools;
non_input =[hidpools outpools];
p_css = net.css;
net.css = 0.0;
dp =0;
for i=1:numel(non_input)
    ind = non_input(i);
    for j=1:numel(net.pool(ind).proj)
        lr  = net.pool(ind).proj(j).lrate;
        if isnan(lr)
           lr = opts.lrate;
        end        
        if (opts.wdecay)
            net.pool(ind).proj(j).dweight = lr * net.pool(ind).proj(j).wed  - ... 
                                           opts.wdecay * net.pool(ind).proj(j).weight + ...
                                           opts.momentum * net.pool(ind).proj(j).dweight;
        else
           net.pool(ind).proj(j).dweight = lr * net.pool(ind).proj(j).wed  + ... 
                                        opts.momentum * net.pool(ind).proj(j).dweight;
        end 
        net.pool(ind).proj(j).weight = net.pool(ind).proj(j).weight + ...
                                       net.pool(ind).proj(j).dweight;
        sqwed = net.pool(ind).proj(j).wed .^ 2;
        net.css = net.css + sum(sqwed(1:end));
        dpprod = net.pool(ind).proj(j).wed .*  net.pool(ind).proj(j).pwed;       
        dp = dp + sum(dpprod(1:end));
        net.pool(ind).proj(j).pwed = net.pool(ind).proj(j).wed;
        net.pool(ind).proj(j).wed(:) = 0;%repmat(0,size(net.pool(ind).proj(j).wed));         
    end
end
den = p_css * net.css;
if den > 0.0
   net.gcor = dp/(sqrt(den));
else
   net.gcor =0.0;
end
constrain_weights();


function constrain_weights()
global net;
for i=1:numel(net.pool)
    for j=1:numel(net.pool(i).proj)
        w = net.pool(i).proj(j).weight; %just for readability
        switch lower(net.pool(i).proj(j).constraint_type)
            case 'prandom'
                 net.pool(i).proj(j).weight(w < 0) = 0.0;
            case 'nrandom'
                 net.pool(i).proj(j).weight(w > 0) = 0.0;
        end
    end
end

function currcount = update_display_step(currcount,pno)
global runparams;
currcount = currcount+1;
if currcount == runparams.count
    currcount = 0;
    update_display(pno);
    if strncmp(runparams.mode,'step',length(runparams.mode))
       currcount = -1;
    end
end

function range = getpatternrange(patterns,procoptions)
N = numel(patterns);
switch procoptions.trainmode(1)
    case 's'  %strain
        range = 1:N;
    case 'p'  %ptrain
        range = randperm(N);
    case 'r' %rtrain
        range = ceil(N * rand(1,N));
    otherwise
        range =1: N;
end