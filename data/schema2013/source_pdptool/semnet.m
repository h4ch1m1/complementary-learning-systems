pdp
loadscript ('semnet.net');
loadtemplate ('semnet.tem');
loadpattern ('file','EightThings.pat','setname','EightThings','usefor','both');
launchnet;
settrainopts ('wrange',0.9,'trainmode','ptrain','lrate',0.1,'momentum',0,'tmax',1.0);
bp_reset;